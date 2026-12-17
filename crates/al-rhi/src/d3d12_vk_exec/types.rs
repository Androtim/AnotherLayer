//! Public specification, command, shader container, and batch result types for
//! [`super::D3d12VkExecutor`].

use al_core::{AlError, FlightRecorder};

/// Resource specification passed when creating/syncing a D3D12 resource inside Vulkan.
#[derive(Debug, Clone)]
pub enum D3d12ExecResourceKind {
    Buffer {
        size_bytes: u64,
        is_upload: bool,
        is_readback: bool,
    },
    Texture2D {
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    },
}

/// `(should_close, resized_to, minimized)` tuple returned by swapchain event polling.
pub type SwapchainEventTuple = (bool, Option<(u32, u32)>, bool);

/// Execution queue family selection matching D3D12 `D3D12_COMMAND_LIST_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum D3d12ExecQueueKind {
    #[default]
    Direct = 0,
    Compute = 2,
    Copy = 3,
}

/// D3D12 placed-resource heap specification (`ID3D12Device::CreateHeap`).
#[derive(Debug, Clone, Copy)]
pub struct D3d12ExecHeapSpec {
    pub id: u64,
    pub size_bytes: u64,
    pub host_visible: bool,
}

/// Resource metadata record paired with a guest D3D12 resource ID.
#[derive(Debug, Clone)]
pub struct D3d12ExecResourceSpec {
    pub id: u64,
    pub kind: D3d12ExecResourceKind,
    /// Optional placed-heap backing `(heap_id, heap_offset)` from `CreatePlacedResource`.
    pub placed_heap: Option<(u64, u64)>,
}

/// Detected shader container classification for D3D12 PSO lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ShaderContainerKind {
    DxbcSm5,
    DxilContainer,
    DxilRawBitcode,
}

/// Inspects raw D3D12 shader bytecode (`DXBC` SM5 vs `DXIL` chunk vs raw LLVM `BC\xc0\xde`).
pub fn detect_shader_container_kind(bytes: &[u8]) -> Result<D3d12ShaderContainerKind, AlError> {
    if bytes.len() >= 4 {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic == al_shader::DXIL_LLVM_BITCODE_MAGIC {
            return Ok(D3d12ShaderContainerKind::DxilRawBitcode);
        }
    }
    if bytes.starts_with(b"DXBC") {
        let parsed = al_shader::parse_dxbc_container(bytes)?;
        if parsed.dxil_info.is_some() {
            return Ok(D3d12ShaderContainerKind::DxilContainer);
        }
        if parsed.sm5_program.is_some() {
            return Ok(D3d12ShaderContainerKind::DxbcSm5);
        }
        return Err(AlError::parse(
            "rhi::d3d12_vk_exec",
            "DXBC container has neither SHEX/SHDR nor DXIL chunk",
        ));
    }
    Err(AlError::parse(
        "rhi::d3d12_vk_exec",
        "unrecognized D3D12 shader bytecode (expected DXBC or LLVM DXIL bitcode)",
    ))
}

/// Automatically routes DXBC (`sm5_spirv`) vs DXIL (`al_shader::compile_dxil_to_spirv`)
/// into validated SPIR-V 1.5 with optional `ALSC v2` caching.
pub fn compile_shader_container_to_spirv(
    bytes: &[u8],
    shader_name: &str,
    wave_target: al_shader::WaveTarget,
    cache: Option<&al_shader::LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<
    (
        D3d12ShaderContainerKind,
        al_shader::CompiledDxbcShader,
        Option<al_shader::CachedShaderArtifact>,
    ),
    AlError,
> {
    let kind = detect_shader_container_kind(bytes)?;
    let (compiled, cached) = match kind {
        D3d12ShaderContainerKind::DxbcSm5 => al_shader::compile_dxbc_to_spirv(
            bytes,
            shader_name,
            wave_target,
            cache,
            device_ids,
            recorder,
        )?,
        D3d12ShaderContainerKind::DxilContainer | D3d12ShaderContainerKind::DxilRawBitcode => {
            al_shader::compile_dxil_to_spirv(
                bytes,
                shader_name,
                wave_target,
                cache,
                device_ids,
                recorder,
            )?
        }
    };
    Ok((kind, compiled, cached))
}

/// Offset applied to pixel-shader SPIR-V Set 0 bindings so VS/CS (`0..99`) and PS (`100..199`)
/// bindings never collide at identical HLSL register indices.
pub const PS_SPIRV_BINDING_OFFSET: u32 = 100;
/// Offset applied to geometry-shader SPIR-V Set 0 bindings (`200..299`).
pub const GS_SPIRV_BINDING_OFFSET: u32 = 200;
/// Offset applied to amplification/task-shader SPIR-V Set 0 bindings (`300..399`).
pub const AS_SPIRV_BINDING_OFFSET: u32 = 300;

pub(super) fn binding_kind_to_exec_code(kind: al_shader::DxbcBindingKind) -> u32 {
    match kind {
        al_shader::DxbcBindingKind::ConstantBuffer => 0,
        al_shader::DxbcBindingKind::TextureSrv => 1,
        al_shader::DxbcBindingKind::StructuredSrv => 2,
        al_shader::DxbcBindingKind::Sampler => 3,
        al_shader::DxbcBindingKind::StructuredUav => 4,
        al_shader::DxbcBindingKind::BindlessTextureArray => 5,
        al_shader::DxbcBindingKind::BindlessStorageBufferArray => 6,
        al_shader::DxbcBindingKind::BindlessSamplerArray => 7,
        al_shader::DxbcBindingKind::TextureSrvArray => 8,
        al_shader::DxbcBindingKind::UavCounter => 9,
        al_shader::DxbcBindingKind::StorageImage => 10,
        al_shader::DxbcBindingKind::AccelerationStructure => 11,
    }
}

/// Set 0 SPIR-V binding declaration extracted from compiled DXBC/DXIL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecShaderBindingSpec {
    pub kind: u32, // 0=CBV, 1=TexSRV, 2=StructSRV, 3=Sampler, 4=StructUAV, 5=BindlessTexArr, 6=BindlessBufArr, 7=BindlessSamplerArr, 8=TexSRVArray, 9=UavCounter, 10=StorageImage, 11=AccelerationStructure
    pub register: u32,
    pub spirv_binding: u32,
}

/// Input element layout extracted from `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[derive(Debug, Clone)]
pub struct D3d12ExecInputElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    /// `0` = `D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA`,
    /// `1` = `D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA`.
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

/// Complete graphics pipeline specification passed from `al-hle`.
#[derive(Debug, Clone)]
pub struct D3d12ExecGraphicsPsoSpec {
    pub id: u64,
    pub vs_spirv: Vec<u32>,
    pub gs_spirv: Option<Vec<u32>>,
    pub as_spirv: Option<Vec<u32>>,
    pub ms_spirv: Option<Vec<u32>>,
    pub ps_spirv: Option<Vec<u32>>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
    pub vs_inputs: Vec<(String, u32, u32)>,
    pub input_elements: Vec<D3d12ExecInputElement>,
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_ccw: bool,
    pub depth_bias: i32,
    pub slope_scaled_depth_bias: f32,
    pub depth_enable: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub blend_enable: [bool; 8],
    pub src_blend: [u32; 8],
    pub dst_blend: [u32; 8],
    pub blend_op: [u32; 8],
    pub src_blend_alpha: [u32; 8],
    pub dst_blend_alpha: [u32; 8],
    pub blend_op_alpha: [u32; 8],
    pub write_mask: [u8; 8],
    pub num_rts: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
}

/// Complete compute pipeline specification passed from `al-hle`.
#[derive(Debug, Clone)]
pub struct D3d12ExecComputePsoSpec {
    pub id: u64,
    pub cs_spirv: Vec<u32>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
}

impl D3d12ExecGraphicsPsoSpec {
    /// Builds a graphics PSO spec directly from raw DXBC/DXIL containers by auto-detecting
    /// SM5 vs SM6 DXIL and lowering each stage to validated SPIR-V 1.5.
    #[allow(clippy::too_many_arguments)]
    pub fn from_shader_containers(
        id: u64,
        vs_bytecode: &[u8],
        ps_bytecode: Option<&[u8]>,
        wave_target: al_shader::WaveTarget,
        input_elements: Vec<D3d12ExecInputElement>,
        fill_mode: u32,
        cull_mode: u32,
        front_ccw: bool,
        depth_bias: i32,
        slope_scaled_depth_bias: f32,
        depth_enable: bool,
        depth_write: bool,
        depth_func: u32,
        blend_enable: [bool; 8],
        src_blend: [u32; 8],
        dst_blend: [u32; 8],
        blend_op: [u32; 8],
        src_blend_alpha: [u32; 8],
        dst_blend_alpha: [u32; 8],
        blend_op_alpha: [u32; 8],
        write_mask: [u8; 8],
        num_rts: u32,
        rtv_formats: [u32; 8],
        dsv_format: u32,
        cache: Option<&al_shader::LocalShaderCache>,
        device_ids: (u32, u32, u32),
        recorder: Option<&FlightRecorder>,
    ) -> Result<
        (
            Self,
            D3d12ShaderContainerKind,
            Option<D3d12ShaderContainerKind>,
        ),
        AlError,
    > {
        let (vs_kind, vs, _) = compile_shader_container_to_spirv(
            vs_bytecode,
            &format!("gfx_pso_{id}_vs"),
            wave_target,
            cache,
            device_ids,
            recorder,
        )?;
        let mut bindings: Vec<D3d12ExecShaderBindingSpec> = vs
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding,
            })
            .collect();
        let (ps_spirv, ps_kind) = if let Some(ps_bytes) = ps_bytecode {
            let (pk, ps, _) = compile_shader_container_to_spirv(
                ps_bytes,
                &format!("gfx_pso_{id}_ps"),
                wave_target,
                cache,
                device_ids,
                recorder,
            )?;
            bindings.extend(ps.bindings.iter().map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding.saturating_add(PS_SPIRV_BINDING_OFFSET),
            }));
            let mut ps_words = ps.spirv.words;
            al_shader::shift_spirv_bindings(&mut ps_words, PS_SPIRV_BINDING_OFFSET);
            (Some(ps_words), Some(pk))
        } else {
            (None, None)
        };
        bindings.sort_by_key(|b| b.spirv_binding);
        bindings.dedup_by_key(|b| b.spirv_binding);
        let vs_inputs = vs
            .input_signature
            .iter()
            .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
            .collect();
        Ok((
            Self {
                id,
                vs_spirv: vs.spirv.words,
                gs_spirv: None,
                as_spirv: None,
                ms_spirv: None,
                ps_spirv,
                bindings,
                vs_inputs,
                input_elements,
                fill_mode,
                cull_mode,
                front_ccw,
                depth_bias,
                slope_scaled_depth_bias,
                depth_enable,
                depth_write,
                depth_func,
                blend_enable,
                src_blend,
                dst_blend,
                blend_op,
                src_blend_alpha,
                dst_blend_alpha,
                blend_op_alpha,
                write_mask,
                num_rts,
                rtv_formats,
                dsv_format,
            },
            vs_kind,
            ps_kind,
        ))
    }
}

impl D3d12ExecComputePsoSpec {
    /// Builds a compute PSO spec directly from raw DXBC/DXIL bytecode by auto-routing SM5 vs DXIL.
    pub fn from_shader_container(
        id: u64,
        cs_bytecode: &[u8],
        wave_target: al_shader::WaveTarget,
        cache: Option<&al_shader::LocalShaderCache>,
        device_ids: (u32, u32, u32),
        recorder: Option<&FlightRecorder>,
    ) -> Result<(Self, D3d12ShaderContainerKind), AlError> {
        let (kind, cs, _) = compile_shader_container_to_spirv(
            cs_bytecode,
            &format!("cmp_pso_{id}_cs"),
            wave_target,
            cache,
            device_ids,
            recorder,
        )?;
        let bindings = cs
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding,
            })
            .collect();
        Ok((
            Self {
                id,
                cs_spirv: cs.spirv.words,
                bindings,
            },
            kind,
        ))
    }
}

/// Resolved binding payload ready for Vulkan descriptor set writes.
#[derive(Debug, Clone)]
pub enum D3d12ExecResolvedBinding {
    UniformBuffer {
        resource_id: u64,
        offset: u64,
        size: u64,
    },
    InlineConstants {
        words: Vec<u32>,
    },
    TextureSrv {
        resource_id: u64,
        most_detailed_mip: u32,
        mip_levels: u32,
    },
    StorageBuffer {
        resource_id: u64,
        offset: u64,
        size: u64,
    },
    StorageImage {
        resource_id: u64,
        mip_slice: u32,
    },
    AccelerationStructure {
        resource_id: u64,
        offset: u64,
    },
    Sampler {
        filter: u32,
        address_u: u32,
        address_v: u32,
        address_w: u32,
        mip_lod_bias: f32,
        max_anisotropy: u32,
        comparison_func: u32,
        min_lod: f32,
        max_lod: f32,
    },
    DescriptorArray(Vec<(u32, D3d12ExecResolvedBinding)>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ExecRtShaderStage {
    RayGeneration,
    Miss,
    ClosestHit,
    AnyHit,
    Intersection,
    Callable,
}

#[derive(Debug, Clone)]
pub struct D3d12ExecRtShaderSpec {
    pub export_name: String,
    pub stage: D3d12ExecRtShaderStage,
    pub spirv: Vec<u32>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
}

#[derive(Debug, Clone)]
pub struct D3d12ExecRtHitGroupSpec {
    pub name: String,
    /// `0` = Triangles (`VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR`),
    /// `1` = Procedural (`VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR`).
    pub group_type: u32,
    pub closest_hit_export: Option<String>,
    pub any_hit_export: Option<String>,
    pub intersection_export: Option<String>,
}

#[derive(Debug, Clone)]
pub struct D3d12ExecRtPsoSpec {
    pub id: u64,
    pub shaders: Vec<D3d12ExecRtShaderSpec>,
    pub hit_groups: Vec<D3d12ExecRtHitGroupSpec>,
    pub max_recursion_depth: u32,
}

#[derive(Debug, Clone)]
pub struct D3d12ExecRtTriangleGeomSpec {
    pub vertex_res_id: u64,
    pub vertex_offset: u64,
    pub vertex_count: u32,
    pub vertex_stride: u32,
    /// DXGI_FORMAT (`2` = R32G32B32A32_FLOAT, `6` = R32G32B32_FLOAT).
    pub vertex_format: u32,
    pub index_res_id: Option<u64>,
    pub index_offset: u64,
    pub index_count: u32,
    /// DXGI_FORMAT (`57` = R16_UINT, `42` = R32_UINT, `0` = none).
    pub index_format: u32,
    pub opaque: bool,
}

#[derive(Debug, Clone)]
pub enum D3d12ExecRtAsInputs {
    BottomLevelTriangles(Vec<D3d12ExecRtTriangleGeomSpec>),
    TopLevelInstances {
        instance_buf_id: u64,
        instance_buf_offset: u64,
        instance_count: u32,
        /// Resolved `(blas_res_id, blas_offset)` for each TLAS instance whose guest D3D12
        /// `AccelerationStructure` VA must be translated to a Vulkan BLAS device address.
        instance_blas_targets: Vec<(u64, u64)>,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12ExecRtPrebuildInfo {
    pub result_data_max_size_bytes: u64,
    pub scratch_data_size_bytes: u64,
    pub update_scratch_data_size_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12ExecRtDispatchTableRegion {
    pub res_id: u64,
    pub offset: u64,
    pub size: u64,
    pub stride: u64,
}

/// Pre-resolved binding entry for one Set 0 SPIR-V binding slot.
#[derive(Debug, Clone)]
pub struct D3d12ExecBoundSlot {
    pub spirv_binding: u32,
    pub kind: u32, // 0=CBV, 1=TexSRV, 2=StructSRV, 3=Sampler, 4=StructUAV, 5=BindlessTexArr, 6=BindlessBufArr, 7=BindlessSamplerArr, 10=StorageImage, 11=AccelerationStructure
    pub stages: u32,
    pub payload: D3d12ExecResolvedBinding,
}

/// Lowered GPU command emitted by `D3D12ComBridge::execute_recorded_lists` into [`super::D3d12VkExecutor`].
#[derive(Debug, Clone)]
pub enum D3d12ExecCommand {
    ClearRtv {
        resource_id: u64,
        mip_slice: u32,
        color: [f32; 4],
        rects: Vec<[i32; 4]>,
    },
    ClearDsv {
        resource_id: u64,
        mip_slice: u32,
        depth: f32,
        stencil: u8,
    },
    CopyBufferRegion {
        dst_id: u64,
        dst_offset: u64,
        src_id: u64,
        src_offset: u64,
        num_bytes: u64,
    },
    CopyBufferToTexture {
        dst_tex_id: u64,
        dst_mip: u32,
        dst_x: u32,
        dst_y: u32,
        src_buf_id: u64,
        src_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
    },
    CopyTextureToBuffer {
        dst_buf_id: u64,
        dst_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
        src_tex_id: u64,
        src_mip: u32,
    },
    CopyTextureToTexture {
        dst_id: u64,
        src_id: u64,
        dst_mip: u32,
        src_mip: u32,
    },
    SetRenderTargets {
        rtvs: Vec<(u64, u32)>,
        dsv: Option<(u64, u32)>,
    },
    SetViewports(Vec<[f32; 6]>),
    SetScissors(Vec<[i32; 4]>),
    SetShadingRate {
        width: u32,
        height: u32,
        combiners: [u32; 2],
    },
    SetTopology(u32),
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<(u64, u64, u32)>, // (res_id, offset, stride)
    },
    SetIndexBuffer(Option<(u64, u64, u32)>), // (res_id, offset, format)
    DrawInstanced {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexedInstanced {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    },
    Dispatch {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
    },
    DispatchMesh {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        x: u32,
        y: u32,
        z: u32,
    },
    AliasingBarrier {
        before_id: u64,
        after_id: u64,
    },
    BeginQuery {
        query_heap_id: u64,
        query_type: u32,
        index: u32,
    },
    EndQuery {
        query_heap_id: u64,
        query_type: u32,
        index: u32,
    },
    ResolveQueryData {
        query_heap_id: u64,
        query_type: u32,
        start_index: u32,
        num_queries: u32,
        dst_res_id: u64,
        aligned_dst_offset: u64,
    },
    SetPredication {
        buffer_res_id: u64,
        offset: u64,
        op: u32,
    },
    BuildRaytracingAs {
        dst_res_id: u64,
        dst_offset: u64,
        scratch_res_id: u64,
        scratch_offset: u64,
        inputs: D3d12ExecRtAsInputs,
    },
    TraceRays {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        raygen: D3d12ExecRtDispatchTableRegion,
        miss: D3d12ExecRtDispatchTableRegion,
        hit_group: D3d12ExecRtDispatchTableRegion,
        callable: D3d12ExecRtDispatchTableRegion,
        width: u32,
        height: u32,
        depth: u32,
    },
}

/// Resolved query payload written back to a D3D12 destination readback buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct D3d12ExecResolvedQuery {
    pub dst_res_id: u64,
    pub aligned_dst_offset: u64,
    pub timestamps: Vec<u64>,
}

/// Readback result returned after GPU batch completion.
#[derive(Debug, Clone)]
pub struct D3d12ExecBatchResult {
    pub readback_buffers: Vec<(u64, Vec<u8>)>,
    pub resolved_queries: Vec<D3d12ExecResolvedQuery>,
    pub draw_calls: usize,
    pub compute_dispatches: usize,
    pub vk_barriers: usize,
    pub exec_time_us: u64,
}
