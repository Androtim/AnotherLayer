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
    Texture2DMsaa {
        width: u32,
        height: u32,
        mip_levels: u32,
        sample_count: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    },
    Texture {
        dimension: u32, // 2=TEX1D, 3=TEX2D, 4=TEX3D
        width: u32,
        height: u32,
        depth_or_array_size: u32,
        mip_levels: u32,
        sample_count: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    },
}

/// Normalized texture creation parameters extracted from [`D3d12ExecResourceKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecTextureParams {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_size: u32,
    pub mip_levels: u32,
    pub sample_count: u32,
    pub dxgi_format: u32,
    pub is_depth: bool,
    pub is_rtv: bool,
    pub is_uav: bool,
    pub allow_simultaneous_access: bool,
}

impl D3d12ExecResourceKind {
    /// Returns normalized texture parameters for texture resource specs, or `None` for buffers.
    #[must_use]
    pub const fn normalized_texture_params(&self) -> Option<D3d12ExecTextureParams> {
        match *self {
            Self::Buffer { .. } => None,
            Self::Texture2D {
                width,
                height,
                mip_levels,
                dxgi_format,
                is_depth,
                is_rtv,
            } => Some(D3d12ExecTextureParams {
                dimension: 3,
                width,
                height,
                depth_or_array_size: 1,
                mip_levels,
                sample_count: 1,
                dxgi_format,
                is_depth,
                is_rtv,
                is_uav: false,
                allow_simultaneous_access: false,
            }),
            Self::Texture2DMsaa {
                width,
                height,
                mip_levels,
                sample_count,
                dxgi_format,
                is_depth,
                is_rtv,
            } => Some(D3d12ExecTextureParams {
                dimension: 3,
                width,
                height,
                depth_or_array_size: 1,
                mip_levels,
                sample_count,
                dxgi_format,
                is_depth,
                is_rtv,
                is_uav: false,
                allow_simultaneous_access: false,
            }),
            Self::Texture {
                dimension,
                width,
                height,
                depth_or_array_size,
                mip_levels,
                sample_count,
                dxgi_format,
                is_depth,
                is_rtv,
            } => Some(D3d12ExecTextureParams {
                dimension,
                width,
                height,
                depth_or_array_size,
                mip_levels,
                sample_count,
                dxgi_format,
                is_depth,
                is_rtv,
                is_uav: false,
                allow_simultaneous_access: false,
            }),
        }
    }
}

/// Standard D3D12 sparse tile byte size (`64 KiB`).
pub const D3D12_STANDARD_TILE_SIZE_BYTES: u64 = 65_536;
/// Sentinel subresource start tile index for packed mip-tail subresources (`D3D12_PACKED_TILE`).
pub const D3D12_PACKED_TILE_INDEX: u32 = u32::MAX;

/// D3D12 tile shape in texels for non-packed mip levels (`D3D12_TILE_SHAPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecTileShape {
    pub width_in_texels: u32,
    pub height_in_texels: u32,
    pub depth_in_texels: u32,
}

/// Packed mip-tail summary (`D3D12_PACKED_MIP_INFO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3d12PackedMipInfo {
    pub num_standard_mips: u8,
    pub num_packed_mips: u8,
    pub num_tiles_for_packed_mips: u32,
    pub start_tile_index_in_overall_resource: u32,
}

/// Per-subresource tile grid description (`D3D12_SUBRESOURCE_TILING`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecSubresourceTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u16,
    pub depth_in_tiles: u16,
    pub start_tile_index_in_overall_resource: u32,
}

/// Complete sparse/reserved resource tiling layout (`GetResourceTiling`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct D3d12ExecResourceTiling {
    pub num_tiles_for_entire_resource: u32,
    pub packed_mip_info: D3d12PackedMipInfo,
    pub tile_shape: D3d12ExecTileShape,
    pub subresource_tilings: Vec<D3d12ExecSubresourceTiling>,
}

/// Tile coordinate (`D3D12_TILED_RESOURCE_COORDINATE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3d12ExecTileCoordinate {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub subresource: u32,
}

/// Tile region extent (`D3D12_TILE_REGION_SIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecTileRegion {
    pub num_tiles: u32,
    pub use_box: bool,
    pub width: u32,
    pub height: u16,
    pub depth: u16,
}

/// Tile range mapping mode (`D3D12_TILE_RANGE_FLAGS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ExecTileRangeFlag {
    /// Linearly maps `tile_count` tiles starting from `heap_tile_offset`.
    None = 0,
    /// Unmaps `tile_count` tiles (`VK_NULL_HANDLE`).
    Null = 1,
    /// Leaves existing mappings for `tile_count` tiles untouched.
    Skip = 2,
    /// Maps all `tile_count` tiles to the single tile at `heap_tile_offset`.
    ReuseSingleTile = 4,
}

impl D3d12ExecTileRangeFlag {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::Null,
            2 => Self::Skip,
            4 => Self::ReuseSingleTile,
            _ => Self::None,
        }
    }
}

/// Heap tile range descriptor passed to `UpdateTileMappings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecTileRange {
    pub flag: D3d12ExecTileRangeFlag,
    pub heap_tile_offset: u32,
    pub tile_count: u32,
}

/// Returns the standard 64 KiB tile dimensions in texels for a DXGI format.
#[must_use]
pub const fn dxgi_format_tile_shape(dxgi_format: u32) -> D3d12ExecTileShape {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/volume-tiled-resources#tile-shapes
    let (w, h) = match dxgi_format {
        // 128-bit (16 B/texel)
        1..=4 => (64, 64),
        // 64-bit (8 B/texel)
        9..=14 => (128, 64),
        // 16-bit (2 B/texel)
        34..=38 | 49..=59 | 85..=86 => (256, 128),
        // 8-bit (1 B/texel)
        60..=65 => (256, 256),
        // BC1 / BC4 (8 B per 4x4 block -> 8192 blocks = 512x256 texels)
        70..=72 | 79..=81 => (512, 256),
        // BC2 / BC3 / BC5 / BC6H / BC7 (16 B per 4x4 block -> 4096 blocks = 256x256 texels)
        73..=78 | 82..=84 | 94..=99 => (256, 256),
        // 32-bit default (R8G8B8A8, B8G8R8A8, R32, D32_FLOAT, R10G10B10A2, R11G11B10)
        _ => (128, 128),
    };
    D3d12ExecTileShape {
        width_in_texels: w,
        height_in_texels: h,
        depth_in_texels: 1,
    }
}

/// Computes spec-accurate D3D12 tiling metadata (`GetResourceTiling`) for a 2D texture or buffer,
/// optionally refined by live Vulkan `VkSparseImageMemoryRequirements` granularity and mip tail.
#[must_use]
pub fn compute_resource_tiling(
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    vk_granularity: Option<[u32; 3]>,
    vk_mip_tail_first_lod: Option<u32>,
    vk_mip_tail_size: Option<u64>,
) -> D3d12ExecResourceTiling {
    compute_resource_tiling_for_dim(
        width,
        height,
        1,
        1,
        mip_levels,
        dxgi_format,
        vk_granularity,
        vk_mip_tail_first_lod,
        vk_mip_tail_size,
    )
}

/// Computes D3D12 tiling metadata for 2D, 2D-array, or 3D sparse/reserved textures,
/// optionally refined by live Vulkan `VkSparseImageMemoryRequirements`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compute_resource_tiling_for_dim(
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    mip_levels: u32,
    dxgi_format: u32,
    vk_granularity: Option<[u32; 3]>,
    vk_mip_tail_first_lod: Option<u32>,
    vk_mip_tail_size: Option<u64>,
) -> D3d12ExecResourceTiling {
    let std_shape = dxgi_format_tile_shape(dxgi_format);
    let tile_shape = if let Some([gw, gh, gd]) = vk_granularity {
        if gw > 0 && gh > 0 {
            D3d12ExecTileShape {
                width_in_texels: gw,
                height_in_texels: gh,
                depth_in_texels: gd.max(1),
            }
        } else {
            std_shape
        }
    } else {
        std_shape
    };
    let w0 = width.max(1);
    let h0 = height.max(1);
    let d0 = depth.max(1);
    // Spec: D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION = 2048.
    let layers = array_layers.clamp(1, 2048);
    let mips = mip_levels.clamp(1, u32::BITS);

    let bytes_per_pixel = match dxgi_format {
        1..=4 => 16u64,
        9..=18 => 8,
        34..=38 | 49..=59 | 85..=86 => 2,
        60..=65 => 1,
        _ => 4,
    };

    let mut subresource_tilings =
        Vec::with_capacity((mips as usize).saturating_mul(layers as usize));
    let mut tile_cursor = 0u32;
    let mut first_packed_mip: Option<u32> = None;
    let mut packed_bytes_est = 0u64;

    if layers > 1 {
        for _layer in 0..layers {
            for m in 0..mips {
                let mw = (w0 >> m).max(1);
                let mh = (h0 >> m).max(1);
                let forced_packed = vk_mip_tail_first_lod.is_some_and(|lod| m >= lod);
                let fits_standard =
                    mw >= tile_shape.width_in_texels && mh >= tile_shape.height_in_texels;
                if !forced_packed && fits_standard {
                    let wt = mw.div_ceil(tile_shape.width_in_texels);
                    let ht =
                        u16::try_from(mh.div_ceil(tile_shape.height_in_texels)).unwrap_or(u16::MAX);
                    let dt = 1u16;
                    subresource_tilings.push(D3d12ExecSubresourceTiling {
                        width_in_tiles: wt,
                        height_in_tiles: ht,
                        depth_in_tiles: dt,
                        start_tile_index_in_overall_resource: tile_cursor,
                    });
                    tile_cursor = tile_cursor.saturating_add(
                        wt.saturating_mul(u32::from(ht))
                            .saturating_mul(u32::from(dt)),
                    );
                } else {
                    subresource_tilings.push(D3d12ExecSubresourceTiling {
                        width_in_tiles: 0,
                        height_in_tiles: 0,
                        depth_in_tiles: 0,
                        start_tile_index_in_overall_resource: D3D12_PACKED_TILE_INDEX,
                    });
                }
            }
        }
        return D3d12ExecResourceTiling {
            num_tiles_for_entire_resource: tile_cursor,
            packed_mip_info: D3d12PackedMipInfo {
                num_standard_mips: mips as u8,
                num_packed_mips: 0,
                num_tiles_for_packed_mips: 0,
                start_tile_index_in_overall_resource: 0,
            },
            tile_shape,
            subresource_tilings,
        };
    }

    for m in 0..mips {
        let mw = (w0 >> m).max(1);
        let mh = (h0 >> m).max(1);
        let md = (d0 >> m).max(1);
        let forced_packed = vk_mip_tail_first_lod.is_some_and(|lod| m >= lod);
        let fits_standard = mw >= tile_shape.width_in_texels
            && mh >= tile_shape.height_in_texels
            && md >= tile_shape.depth_in_texels;
        if first_packed_mip.is_none() && !forced_packed && fits_standard {
            let wt = mw.div_ceil(tile_shape.width_in_texels);
            let ht = u16::try_from(mh.div_ceil(tile_shape.height_in_texels)).unwrap_or(u16::MAX);
            let dt = u16::try_from(md.div_ceil(tile_shape.depth_in_texels)).unwrap_or(u16::MAX);
            subresource_tilings.push(D3d12ExecSubresourceTiling {
                width_in_tiles: wt,
                height_in_tiles: ht,
                depth_in_tiles: dt,
                start_tile_index_in_overall_resource: tile_cursor,
            });
            tile_cursor = tile_cursor.saturating_add(
                wt.saturating_mul(u32::from(ht))
                    .saturating_mul(u32::from(dt)),
            );
        } else {
            if first_packed_mip.is_none() {
                first_packed_mip = Some(m);
            }
            packed_bytes_est = packed_bytes_est.saturating_add(
                u64::from(mw)
                    .saturating_mul(u64::from(mh))
                    .saturating_mul(u64::from(md))
                    .saturating_mul(bytes_per_pixel),
            );
            subresource_tilings.push(D3d12ExecSubresourceTiling {
                width_in_tiles: 0,
                height_in_tiles: 0,
                depth_in_tiles: 0,
                start_tile_index_in_overall_resource: D3D12_PACKED_TILE_INDEX,
            });
        }
    }

    let (num_standard_mips, num_packed_mips, num_tiles_for_packed_mips, start_packed) =
        if let Some(first_packed) = first_packed_mip {
            let packed_count = mips - first_packed;
            let tail_tiles = match vk_mip_tail_size {
                Some(sz) if sz > 0 => {
                    u32::try_from(sz.div_ceil(D3D12_STANDARD_TILE_SIZE_BYTES)).unwrap_or(u32::MAX)
                }
                _ => u32::try_from(
                    packed_bytes_est
                        .div_ceil(D3D12_STANDARD_TILE_SIZE_BYTES)
                        .max(1),
                )
                .unwrap_or(u32::MAX),
            };
            (
                first_packed as u8,
                packed_count as u8,
                tail_tiles,
                tile_cursor,
            )
        } else {
            (mips as u8, 0, 0, 0)
        };

    D3d12ExecResourceTiling {
        num_tiles_for_entire_resource: tile_cursor.saturating_add(num_tiles_for_packed_mips),
        packed_mip_info: D3d12PackedMipInfo {
            num_standard_mips,
            num_packed_mips,
            num_tiles_for_packed_mips,
            start_tile_index_in_overall_resource: start_packed,
        },
        tile_shape,
        subresource_tilings,
    }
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
/// Offset applied to hull/tessellation-control-shader SPIR-V Set 0 bindings (`400..499`).
pub const HS_SPIRV_BINDING_OFFSET: u32 = 400;
/// Offset applied to domain/tessellation-evaluation-shader SPIR-V Set 0 bindings (`500..599`).
pub const DS_SPIRV_BINDING_OFFSET: u32 = 500;

/// Conservative rasterization mode lowered from `D3D12_CONSERVATIVE_RASTERIZATION_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum D3d12ExecConservativeRasterMode {
    #[default]
    Off = 0,
    On = 1,
}

impl D3d12ExecConservativeRasterMode {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::On,
            _ => Self::Off,
        }
    }
}

/// Output-merger bitwise logic operation mapped from `D3D12_LOGIC_OP`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_logic_op
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum D3d12ExecLogicOp {
    Clear = 0,
    Set = 1,
    Copy = 2,
    CopyInverted = 3,
    #[default]
    Noop = 4,
    Invert = 5,
    And = 6,
    Nand = 7,
    Or = 8,
    Nor = 9,
    Xor = 10,
    Equiv = 11,
    AndReverse = 12,
    AndInverted = 13,
    OrReverse = 14,
    OrInverted = 15,
}

impl D3d12ExecLogicOp {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Clear,
            1 => Self::Set,
            2 => Self::Copy,
            3 => Self::CopyInverted,
            4 => Self::Noop,
            5 => Self::Invert,
            6 => Self::And,
            7 => Self::Nand,
            8 => Self::Or,
            9 => Self::Nor,
            10 => Self::Xor,
            11 => Self::Equiv,
            12 => Self::AndReverse,
            13 => Self::AndInverted,
            14 => Self::OrReverse,
            15 => Self::OrInverted,
            _ => Self::Noop,
        }
    }

    #[must_use]
    pub const fn to_vk(self) -> u32 {
        super::ffi::d3d12_logic_op_to_vk(self as u32)
    }
}

/// Index-buffer strip-cut primitive restart mode mapped from `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_index_buffer_strip_cut_value
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum D3d12ExecStripCutValue {
    #[default]
    Disabled = 0,
    Cut0xFFFF = 1,
    Cut0xFFFFFFFF = 2,
}

impl D3d12ExecStripCutValue {
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::Cut0xFFFF,
            2 => Self::Cut0xFFFFFFFF,
            _ => Self::Disabled,
        }
    }
}

/// Optional modern graphics PSO extensions (`VK_KHR` / core tessellation, conservative raster,
/// sample shading, output-merger logic ops, and strip-cut primitive restart) attached to a
/// `pso_id` on [`super::D3d12VkExecutor`] without altering the base [`D3d12ExecGraphicsPsoSpec`]
/// ABI.
#[derive(Debug, Clone, Default)]
pub struct D3d12ExecGraphicsPsoExt {
    pub hull_spirv: Option<Vec<u32>>,
    pub domain_spirv: Option<Vec<u32>>,
    /// Explicit patch control-point count (`1..=32`). `0` infers from the draw topology
    /// (`D3D_PRIMITIVE_TOPOLOGY_*_CONTROL_POINT_PATCHLIST`, `33..=64`) or defaults to `3`.
    pub patch_control_points: u32,
    pub conservative_raster: D3d12ExecConservativeRasterMode,
    /// Optional per-sample MSAA fragment shading (`VkPipelineMultisampleStateCreateInfo::sampleShadingEnable`).
    pub sample_shading_enable: bool,
    /// Fraction in `[0.0, 1.0]` of samples shaded per fragment when `sample_shading_enable` is true.
    pub min_sample_shading: f32,
    /// Enables bitwise output-merger logic operations (`VkPipelineColorBlendStateCreateInfo::logicOpEnable`).
    pub logic_op_enable: bool,
    /// Output-merger logic operation mapped from `D3D12_LOGIC_OP` (`VkLogicOp`).
    pub logic_op: D3d12ExecLogicOp,
    /// Strip-cut primitive restart index value mapped from `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`.
    pub ib_strip_cut_value: D3d12ExecStripCutValue,
    /// Optional Vulkan 1.1 multiview dynamic rendering `viewMask`. `0` disables multiview
    /// broadcasting (single-view default, fully backward-compatible).
    pub view_mask: u32,
    /// Optional multisample coverage mask (`VkPipelineMultisampleStateCreateInfo::pSampleMask`).
    /// `None` enables all samples (equivalent to `0xFFFF_FFFF`).
    pub sample_mask: Option<u32>,
    /// Maximum (or minimum when negative) depth bias clamp mapped from
    /// `D3D12_RASTERIZER_DESC::DepthBiasClamp` (`0.0` disables clamping).
    pub depth_bias_clamp: f32,
}

/// Depth/stencil and color MSAA resolve mode mapped from `D3D12_RESOLVE_MODE`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum D3d12ExecResolveMode {
    Decompress = 0,
    Min = 1,
    Max = 2,
    #[default]
    Average = 3,
    SampleZero = 4,
}

impl D3d12ExecGraphicsPsoExt {
    #[must_use]
    pub fn with_tessellation(
        mut self,
        hull_spirv: Vec<u32>,
        domain_spirv: Vec<u32>,
        patch_control_points: u32,
    ) -> Self {
        self.hull_spirv = Some(hull_spirv);
        self.domain_spirv = Some(domain_spirv);
        self.patch_control_points = patch_control_points;
        self
    }

    #[must_use]
    pub const fn with_conservative_raster(mut self, mode: D3d12ExecConservativeRasterMode) -> Self {
        self.conservative_raster = mode;
        self
    }

    #[must_use]
    pub const fn with_sample_shading(mut self, enable: bool, min_sample_shading: f32) -> Self {
        self.sample_shading_enable = enable;
        self.min_sample_shading = min_sample_shading;
        self
    }

    #[must_use]
    pub const fn with_logic_op(mut self, enable: bool, logic_op: D3d12ExecLogicOp) -> Self {
        self.logic_op_enable = enable;
        self.logic_op = logic_op;
        self
    }

    #[must_use]
    pub const fn with_strip_cut_value(mut self, value: D3d12ExecStripCutValue) -> Self {
        self.ib_strip_cut_value = value;
        self
    }

    /// Sets Vulkan 1.1 multiview dynamic rendering `viewMask` (`0` disables multiview).
    #[must_use]
    pub const fn with_view_mask(mut self, view_mask: u32) -> Self {
        self.view_mask = view_mask;
        self
    }

    /// Sets the multisample coverage mask (`VkPipelineMultisampleStateCreateInfo::pSampleMask`).
    #[must_use]
    pub const fn with_sample_mask(mut self, sample_mask: u32) -> Self {
        self.sample_mask = Some(sample_mask);
        self
    }

    /// Sets `D3D12_RASTERIZER_DESC::DepthBiasClamp` (`0.0` disables clamping).
    #[must_use]
    pub const fn with_depth_bias_clamp(mut self, depth_bias_clamp: f32) -> Self {
        self.depth_bias_clamp = depth_bias_clamp;
        self
    }
}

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
        al_shader::DxbcBindingKind::TexelBufferSrv => 12,
        al_shader::DxbcBindingKind::TexelBufferUav => 13,
    }
}

/// Set 0 SPIR-V binding declaration extracted from compiled DXBC/DXIL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecShaderBindingSpec {
    pub kind: u32, // 0=CBV, 1=TexSRV, 2=StructSRV, 3=Sampler, 4=StructUAV, 5=BindlessTexArr, 6=BindlessBufArr, 7=BindlessSamplerArr, 8=TexSRVArray, 9=UavCounter, 10=StorageImage, 11=AccelerationStructure, 12=TexelBufferSrv, 13=TexelBufferUav
    pub register: u32,
    pub space: u32,
    pub spirv_binding: u32,
}

/// Input element layout extracted from `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecStencilOpDesc {
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub pass_op: u32,
    pub func: u32,
}

impl Default for D3d12ExecStencilOpDesc {
    fn default() -> Self {
        Self {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 8,
        }
    }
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
    pub depth_bounds_test_enable: bool,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_stencil: D3d12ExecStencilOpDesc,
    pub back_stencil: D3d12ExecStencilOpDesc,
    pub sample_count: u32,
    pub depth_clamp_enable: bool,
    pub alpha_to_coverage_enable: bool,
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

impl D3d12ExecGraphicsPsoSpec {
    /// Sets `depth_bounds_test_enable` on a constructed graphics PSO specification.
    #[must_use]
    pub const fn with_depth_bounds_test(mut self, enable: bool) -> Self {
        self.depth_bounds_test_enable = enable;
        self
    }

    /// Sets `alpha_to_coverage_enable` on a constructed graphics PSO specification.
    #[must_use]
    pub const fn with_alpha_to_coverage(mut self, enable: bool) -> Self {
        self.alpha_to_coverage_enable = enable;
        self
    }

    /// Sets `depth_clamp_enable` on a constructed graphics PSO specification.
    #[must_use]
    pub const fn with_depth_clamp(mut self, enable: bool) -> Self {
        self.depth_clamp_enable = enable;
        self
    }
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
                space: b.space,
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
                space: b.space,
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
                depth_bounds_test_enable: false,
                stencil_enable: false,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_stencil: D3d12ExecStencilOpDesc::default(),
                back_stencil: D3d12ExecStencilOpDesc::default(),
                sample_count: 1,
                depth_clamp_enable: false,
                alpha_to_coverage_enable: false,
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
                space: b.space,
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
        dxgi_format: u32,
        view_dimension: u32,
        shader_4_component_mapping: u32,
        first_array_slice: u32,
        array_size: u32,
    },
    StorageBuffer {
        resource_id: u64,
        offset: u64,
        size: u64,
    },
    TexelBuffer {
        resource_id: u64,
        dxgi_format: u32,
        offset: u64,
        size: u64,
    },
    StorageImage {
        resource_id: u64,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
        view_dimension: u32,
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
        border_color: u32,
        custom_border_rgba: Option<[f32; 4]>,
        min_lod: f32,
        max_lod: f32,
    },
    DescriptorArray(Vec<(u32, D3d12ExecResolvedBinding)>),
}

impl D3d12ExecResolvedBinding {
    /// Builds a default-mapped 2D texture SRV binding covering all mips from `most_detailed_mip`.
    #[must_use]
    pub const fn texture_srv_2d(resource_id: u64, most_detailed_mip: u32, mip_levels: u32) -> Self {
        Self::TextureSrv {
            resource_id,
            most_detailed_mip,
            mip_levels,
            dxgi_format: 0,
            view_dimension: 4,
            shader_4_component_mapping: 0x1688,
            first_array_slice: 0,
            array_size: 1,
        }
    }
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
pub struct D3d12ExecRtAabbGeomSpec {
    pub aabb_res_id: u64,
    pub aabb_offset: u64,
    pub aabb_count: u32,
    pub aabb_stride: u32,
    pub opaque: bool,
}

#[derive(Debug, Clone)]
pub enum D3d12ExecRtGeomSpec {
    Triangles(D3d12ExecRtTriangleGeomSpec),
    Aabbs(D3d12ExecRtAabbGeomSpec),
}

#[derive(Debug, Clone)]
pub enum D3d12ExecRtAsInputs {
    BottomLevelTriangles(Vec<D3d12ExecRtTriangleGeomSpec>),
    BottomLevelGeometries(Vec<D3d12ExecRtGeomSpec>),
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

/// Render target or depth-stencil subresource target bound in `SetRenderTargets`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecRenderTarget {
    pub resource_id: u64,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

impl D3d12ExecRenderTarget {
    #[must_use]
    pub const fn mip(resource_id: u64, mip_slice: u32) -> Self {
        Self {
            resource_id,
            mip_slice,
            first_array_slice: 0,
            array_size: 1,
        }
    }
}

/// Global barrier payload lowered from `ID3D12GraphicsCommandList7::Barrier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecEnhancedGlobalBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// Buffer barrier payload lowered from `ID3D12GraphicsCommandList7::Barrier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecEnhancedBufferBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub resource_id: u64,
    pub offset: u64,
    pub size: u64,
}

/// Texture barrier payload lowered from `ID3D12GraphicsCommandList7::Barrier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecEnhancedTextureBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub resource_id: u64,
    pub subresources: [u32; 6],
    pub flags: u32,
}

/// Single barrier item inside [`D3d12ExecCommand::EnhancedBarriers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ExecEnhancedBarrier {
    Global(D3d12ExecEnhancedGlobalBarrier),
    Buffer(D3d12ExecEnhancedBufferBarrier),
    Texture(D3d12ExecEnhancedTextureBarrier),
}

/// Argument entry inside a multi-argument [`D3d12ExecCommand::ExecuteIndirect`] signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ExecIndirectArg {
    /// Updates `num_32bit_values` words of inline root constants starting at
    /// `dest_offset_in_32bit_values` in the `InlineConstants` binding targeting `spirv_binding`.
    SetRootConstants {
        spirv_binding: u32,
        dest_offset_in_32bit_values: u32,
        num_32bit_values: u32,
    },
    /// Executes an indexed draw reading 20-byte `D3D12_DRAW_INDEXED_ARGUMENTS`
    /// `(index_count, instance_count, first_index, vertex_offset, first_instance)`.
    DrawIndexedInstanced,
    /// Executes a compute dispatch reading 12-byte `D3D12_DISPATCH_ARGUMENTS`
    /// `(thread_group_count_x, thread_group_count_y, thread_group_count_z)`.
    Dispatch,
}

impl D3d12ExecIndirectArg {
    /// Returns the byte size consumed by this argument inside one indirect command record.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::SetRootConstants {
                num_32bit_values, ..
            } => num_32bit_values.saturating_mul(4),
            Self::DrawIndexedInstanced => 20,
            Self::Dispatch => 12,
        }
    }

    /// Checked byte size for this indirect argument, returning `None` on `u32` overflow.
    #[must_use]
    pub const fn checked_byte_size(self) -> Option<u32> {
        match self {
            Self::SetRootConstants {
                num_32bit_values, ..
            } => num_32bit_values.checked_mul(4),
            Self::DrawIndexedInstanced => Some(20),
            Self::Dispatch => Some(12),
        }
    }
}

/// Lowered GPU command emitted by `D3D12ComBridge::execute_recorded_lists` into [`super::D3d12VkExecutor`].
#[derive(Debug, Clone)]
pub enum D3d12ExecCommand {
    EnhancedBarriers(Vec<D3d12ExecEnhancedBarrier>),
    ResourceBarrier {
        resource_id: u64,
        before: u32,
        after: u32,
    },
    ClearRtv {
        resource_id: u64,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
        color: [f32; 4],
        rects: Vec<[i32; 4]>,
    },
    ClearDsv {
        resource_id: u64,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
        clear_flags: u8,
        depth: f32,
        stencil: u8,
        rects: Vec<[i32; 4]>,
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
        dst_array_slice: u32,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src_buf_id: u64,
        src_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
        depth: u32,
    },
    CopyTextureToBuffer {
        dst_buf_id: u64,
        dst_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
        src_tex_id: u64,
        src_mip: u32,
        src_array_slice: u32,
    },
    CopyTextureToTexture {
        dst_id: u64,
        src_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        src_mip: u32,
        src_array_slice: u32,
    },
    CopyTextureToTextureRegion {
        dst_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        dst_offset: [u32; 3],
        src_id: u64,
        src_mip: u32,
        src_array_slice: u32,
        src_offset: [u32; 3],
        extent: [u32; 3],
    },
    FillBuffer {
        dst_id: u64,
        dst_offset: u64,
        num_bytes: u64,
        pattern: Vec<u8>,
    },
    ClearTextureRegion {
        dst_id: u64,
        mip_slice: u32,
        array_slice: u32,
        color_bits: [u32; 4],
        dst_box: Option<[u32; 6]>,
    },
    ResolveSubresource {
        dst_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        dst_offset: [u32; 2],
        src_id: u64,
        src_mip: u32,
        src_array_slice: u32,
        src_offset: [u32; 2],
        extent: [u32; 2],
    },
    /// Extended `ResolveSubresourceRegion` carrying an explicit `D3d12ExecResolveMode`
    /// for MSAA depth/stencil resolves (`VK_KHR_depth_stencil_resolve` / Vulkan 1.2 core)
    /// as well as color resolves.
    ResolveSubresourceRegion {
        dst_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        dst_offset: [u32; 2],
        src_id: u64,
        src_mip: u32,
        src_array_slice: u32,
        src_offset: [u32; 2],
        extent: [u32; 2],
        mode: D3d12ExecResolveMode,
    },
    /// Hints that the specified subresource range's prior contents are discarded
    /// (`ID3D12GraphicsCommandList::DiscardResource`). Uses `VK_ATTACHMENT_LOAD_OP_DONT_CARE`
    /// on the next rendering pass and per-subresource `UNDEFINED` layout invalidation without
    /// modifying live adjacent mips or array slices.
    DiscardResource {
        resource_id: u64,
        mip_slice: u32,
        mip_count: u32,
        first_array_slice: u32,
        array_count: u32,
    },
    SetRenderTargets {
        rtvs: Vec<D3d12ExecRenderTarget>,
        dsv: Option<D3d12ExecRenderTarget>,
    },
    /// Optional per-slot DXGI format overrides applied to subsequent `SetRenderTargets` / draw
    /// passes (for example, binding a `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` RTV view over a mutable
    /// `B8G8R8A8_TYPELESS` target) without altering [`D3d12ExecRenderTarget`].
    SetRenderTargetFormatOverrides {
        rtv_dxgi_formats: Vec<Option<u32>>,
    },
    SetViewports(Vec<[f32; 6]>),
    SetScissors(Vec<[i32; 4]>),
    SetShadingRate {
        width: u32,
        height: u32,
        combiners: [u32; 2],
    },
    SetShadingRateImage(Option<u64>),
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    SetDepthBias {
        constant_factor: f32,
        clamp: f32,
        slope_factor: f32,
    },
    SetLineWidth(f32),
    SetStencilRef(u32),
    SetBlendFactor([f32; 4]),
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
    /// Multi-argument D3D12 `ExecuteIndirect` executing a sequence of records from `arg_buf_id`
    /// where each record may update inline root constants (`SetRootConstants`) and emit indexed
    /// draws (`DrawIndexedInstanced`) or compute dispatches (`Dispatch`) with explicit `stride`
    /// and optional `count_buf_id` clamping.
    ExecuteIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        args: Vec<D3d12ExecIndirectArg>,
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
    DispatchIndirectCounted {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    },
    DispatchMesh {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchMeshIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        draw_count: u32,
        stride: u32,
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
    /// Extended acceleration structure build/update supporting D3D12
    /// `ALLOW_UPDATE` / `PERFORM_UPDATE` refits and optional separate source AS.
    BuildRaytracingAsEx {
        dst_res_id: u64,
        dst_offset: u64,
        scratch_res_id: u64,
        scratch_offset: u64,
        src_res_id: Option<u64>,
        src_offset: u64,
        build_flags: u32,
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
    DispatchRaysIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        raygen: D3d12ExecRtDispatchTableRegion,
        miss: D3d12ExecRtDispatchTableRegion,
        hit_group: D3d12ExecRtDispatchTableRegion,
        callable: D3d12ExecRtDispatchTableRegion,
        arg_buf_id: u64,
        arg_offset: u64,
    },
    /// Executes a D3D12 command bundle via a Vulkan `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command
    /// buffer with `VkCommandBufferInheritanceRenderingInfo` inside a dynamic rendering pass
    /// carrying `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT`.
    ExecuteBundle(Vec<D3d12ExecCommand>),
}

/// Byte-range upload slice written into a host-visible buffer at `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecUploadSlice<'a> {
    pub res_id: u64,
    pub offset: u64,
    pub bytes: &'a [u8],
}

impl<'a> D3d12ExecUploadSlice<'a> {
    /// Creates a partial byte-range upload slice written at `buffer_base + offset`.
    #[must_use]
    pub const fn new(res_id: u64, offset: u64, bytes: &'a [u8]) -> Self {
        Self {
            res_id,
            offset,
            bytes,
        }
    }

    /// Creates a full-buffer upload slice starting at byte offset `0`.
    #[must_use]
    pub const fn full(res_id: u64, bytes: &'a [u8]) -> Self {
        Self {
            res_id,
            offset: 0,
            bytes,
        }
    }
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
    /// Queue slot (`0=Direct`, `1=Compute`, `2=Copy`) that received this batch submission.
    pub submitted_queue_slot: usize,
    /// Queue timeline value signaled on completion, or `None` if deferred on a shared `VkQueue`.
    pub submitted_timeline_val: Option<u64>,
}

/// Cumulative barrier coalescing counters recorded by [`crate::D3d12VkExecutor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BarrierCoalesceTelemetry {
    pub pipeline_barrier_calls: u64,
    pub barriers_emitted: u64,
    pub input_barrier_commands: u64,
    pub consecutive_runs_coalesced: u64,
    pub image_chain_folds: u64,
    pub conflict_flushes: u64,
}

/// Default ceiling of idle inline-UBO / staging chunks retained when VRAM headroom is healthy.
pub const DEFAULT_INLINE_UBO_FREE_CHUNK_CAP: usize = 16;

/// Snapshot of multi-frame-in-flight retirement queues and staging/inline-UBO pools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecRingRetirementStats {
    pub pending_submits: usize,
    pub deferred_shared_submits: usize,
    pub pending_res_destroys: usize,
    pub pending_slab_retires: usize,
    pub inline_ubo_active_chunks: usize,
    pub inline_ubo_free_chunks: usize,
    pub inline_ubo_bufs: usize,
    pub active_slab_count: usize,
    pub resident_slab_bytes: u64,
    pub exec_tracker_seqs: [u64; 3],
}

/// Summary returned by [`crate::D3d12VkExecutor::trim_pools_under_pressure`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecMemoryTrimStats {
    pub destroyed_pending_resources: usize,
    pub reclaimed_slab_count: usize,
    pub reclaimed_slab_bytes: u64,
    pub trimmed_inline_ubo_chunks: usize,
    pub trimmed_inline_ubo_bytes: u64,
    pub new_inline_ubo_free_chunk_cap: usize,
    pub remaining_pending_destroys: usize,
    pub remaining_inline_ubo_free_chunks: usize,
}
