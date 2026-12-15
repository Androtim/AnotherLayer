//! Xbox Graphics texture layout & swizzle-mode computation shim (`xg_xs.dll`).
//!
//! Implements `XGCreateTextureComputer` and `XGSuggestSwizzleMode` for general 2D, 3D,
//! block-compressed (`BC1`/`BC3`/`BC5`/`BC7`), and uncompressed (`RGBA8`/`RGBA16F`/`RGBA32F`)
//! mipmap chains, computing D3D12-aligned row/slice pitches and connecting small textures
//! (`<= 64 KiB`) directly to `rexs_rhi::SmallTexturePool` 4 KiB sub-allocation.
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/reference/graphics/xg/xg
// Spec: https://microsoft.github.io/DirectX-Specs/d3d/D3D12SmallResources.html

use rexs_core::{FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain, TelemetryValue};
use rexs_rhi::{
    SmallTextureAlloc, SmallTexturePool, SMALL_TEX_BLOCK_BYTES, SMALL_TEX_MAX_BYTES,
    STANDARD_TEXTURE_PLACEMENT_BYTES,
};
use std::collections::BTreeMap;

/// D3D12/XG linear texture row pitch alignment (256 bytes).
pub const XG_ROW_PITCH_ALIGNMENT: u64 = 256;
/// Standard placed texture alignment without 4 KiB small-resource packing (64 KiB).
pub const XG_STANDARD_TILE_BYTES: u64 = STANDARD_TEXTURE_PLACEMENT_BYTES;

/// Opaque handle to an `XGTextureAddressComputer` instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XgComputerHandle(pub u64);

/// Supported DXGI/XG pixel & block-compressed formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XgFormat {
    R8Unorm,
    R8G8B8A8Unorm,
    B8G8R8A8Unorm,
    R16G16B16A16Float,
    R32G32B32A32Float,
    D32Float,
    Bc1Unorm,
    Bc3Unorm,
    Bc5Unorm,
    Bc7Unorm,
}

impl XgFormat {
    /// Returns `(block_width, block_height, bytes_per_block_or_pixel)`.
    #[must_use]
    pub const fn block_metrics(self) -> (u32, u32, u32) {
        match self {
            Self::R8Unorm => (1, 1, 1),
            Self::R8G8B8A8Unorm | Self::B8G8R8A8Unorm | Self::D32Float => (1, 1, 4),
            Self::R16G16B16A16Float | Self::Bc1Unorm => (
                if matches!(self, Self::Bc1Unorm) { 4 } else { 1 },
                if matches!(self, Self::Bc1Unorm) { 4 } else { 1 },
                8,
            ),
            Self::R32G32B32A32Float => (1, 1, 16),
            Self::Bc3Unorm | Self::Bc5Unorm | Self::Bc7Unorm => (4, 4, 16),
        }
    }

    #[must_use]
    pub const fn is_block_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1Unorm | Self::Bc3Unorm | Self::Bc5Unorm | Self::Bc7Unorm
        )
    }

    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::D32Float)
    }
}

/// Texture dimensionality (`2D` vs `3D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XgTextureDimension {
    Tex2D,
    Tex3D,
}

/// Optimal tile / swizzle layout mode returned by `XGSuggestSwizzleMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XgSwizzleMode {
    Linear,
    Standard4KB,
    Standard64KB,
    Displayable64KB,
    Depth64KB,
    Volume64KB,
}

impl XgSwizzleMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Standard4KB => "Standard4KB",
            Self::Standard64KB => "Standard64KB",
            Self::Displayable64KB => "Displayable64KB",
            Self::Depth64KB => "Depth64KB",
            Self::Volume64KB => "Volume64KB",
        }
    }

    #[must_use]
    pub const fn base_alignment_bytes(self) -> u64 {
        match self {
            Self::Linear => XG_ROW_PITCH_ALIGNMENT,
            Self::Standard4KB => SMALL_TEX_BLOCK_BYTES,
            Self::Standard64KB | Self::Displayable64KB | Self::Depth64KB | Self::Volume64KB => {
                XG_STANDARD_TILE_BYTES
            }
        }
    }
}

/// Texture description passed to `XGCreateTextureComputer` and `XGSuggestSwizzleMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XgTextureDesc {
    pub dimension: XgTextureDimension,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_size: u32,
    pub mip_levels: u32,
    pub format: XgFormat,
    pub allow_display: bool,
    pub allow_render_target: bool,
    pub allow_unordered_access: bool,
}

/// Layout metrics for a single mipmap level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XgMipLevelLayout {
    pub mip_level: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub offset_bytes: u64,
    pub row_pitch_bytes: u64,
    pub slice_pitch_bytes: u64,
    pub size_bytes: u64,
}

/// Full computed mipmap layout & tile-mode assignment for an Xbox texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XgTextureLayout {
    pub swizzle_mode: XgSwizzleMode,
    pub base_alignment_bytes: u64,
    pub total_size_bytes: u64,
    pub eligible_for_4kib_pool: bool,
    pub saved_vs_64kib_bytes: u64,
    pub mips: Vec<XgMipLevelLayout>,
}

/// Stateless/stateful `xg_xs.dll` runtime managing texture address computers.
#[derive(Debug, Default)]
pub struct XgLayoutRuntime {
    next_id: u64,
    computers: BTreeMap<XgComputerHandle, XgTextureLayout>,
}

impl XgLayoutRuntime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            computers: BTreeMap::new(),
        }
    }

    /// Selects the optimal tile/swizzle mode (`XGSuggestSwizzleMode`).
    pub fn suggest_swizzle_mode(
        &self,
        desc: &XgTextureDesc,
        recorder: &FlightRecorder,
    ) -> Result<XgSwizzleMode, RexsError> {
        let layout = compute_texture_layout(desc)?;
        recorder.record_hle_call(
            "xg_xs.dll",
            "XGSuggestSwizzleMode",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "swizzle_mode".to_owned(),
            TelemetryValue::Str(layout.swizzle_mode.as_str().to_owned()),
        );
        fields.insert(
            "eligible_4kib_pool".to_owned(),
            TelemetryValue::Bool(layout.eligible_for_4kib_pool),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xg_suggest_swizzle_mode",
            None,
            format!(
                "XGSuggestSwizzleMode({}x{}x{}, mips={}) -> {} (4KiB_pool={})",
                desc.width,
                desc.height,
                desc.depth_or_array_size,
                desc.mip_levels,
                layout.swizzle_mode.as_str(),
                layout.eligible_for_4kib_pool
            ),
            fields,
        );
        Ok(layout.swizzle_mode)
    }

    /// Creates a texture address computer (`XGCreateTextureComputer`) and computes its full layout.
    pub fn create_texture_computer(
        &mut self,
        desc: &XgTextureDesc,
        recorder: &FlightRecorder,
    ) -> Result<(XgComputerHandle, XgTextureLayout), RexsError> {
        let layout = compute_texture_layout(desc)?;
        let handle = XgComputerHandle(self.next_id);
        self.next_id += 1;
        self.computers.insert(handle, layout.clone());

        recorder.record_hle_call(
            "xg_xs.dll",
            "XGCreateTextureComputer",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("computer_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "total_bytes".to_owned(),
            TelemetryValue::U64(layout.total_size_bytes),
        );
        fields.insert(
            "alignment_bytes".to_owned(),
            TelemetryValue::U64(layout.base_alignment_bytes),
        );
        fields.insert(
            "saved_vs_64kib_bytes".to_owned(),
            TelemetryValue::U64(layout.saved_vs_64kib_bytes),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xg_create_texture_computer",
            None,
            format!(
                "XGCreateTextureComputer -> handle={} mode={} size={} B align={} B",
                handle.0,
                layout.swizzle_mode.as_str(),
                layout.total_size_bytes,
                layout.base_alignment_bytes
            ),
            fields,
        );
        Ok((handle, layout))
    }

    /// Places a small texture (`<= 64 KiB`) computed by `XGCreateTextureComputer` into `rexs_rhi::SmallTexturePool`.
    pub fn place_in_small_texture_pool(
        &self,
        handle: XgComputerHandle,
        pool: &mut SmallTexturePool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<SmallTextureAlloc, RexsError> {
        let layout = self.computers.get(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::xg_layout",
                format!("unknown XgComputerHandle {}", handle.0),
            )
        })?;
        if !layout.eligible_for_4kib_pool {
            return Err(RexsError::invalid_input(
                "hle::xg_layout",
                format!(
                    "texture layout ({} B) exceeds 64 KiB small-texture pool limit",
                    layout.total_size_bytes
                ),
            ));
        }
        pool.alloc(layout.total_size_bytes, recorder)
    }

    #[must_use]
    pub fn get_layout(&self, handle: XgComputerHandle) -> Option<&XgTextureLayout> {
        self.computers.get(&handle)
    }
}

/// Computes full 2D/3D/BCn/RGBA8 mipmap layout, pitches, optimal swizzle mode, and 4 KiB pool eligibility.
pub fn compute_texture_layout(desc: &XgTextureDesc) -> Result<XgTextureLayout, RexsError> {
    if desc.width == 0 || desc.height == 0 || desc.depth_or_array_size == 0 || desc.mip_levels == 0
    {
        return Err(RexsError::invalid_input(
            "hle::xg_layout",
            "texture dimensions and mip_levels must be > 0",
        ));
    }

    let (bw, bh, bpb) = desc.format.block_metrics();
    let mut mips = Vec::with_capacity(desc.mip_levels as usize);
    let mut running_offset = 0u64;

    for mip in 0..desc.mip_levels {
        let mw = (desc.width >> mip).max(1);
        let mh = (desc.height >> mip).max(1);
        let md = match desc.dimension {
            XgTextureDimension::Tex2D => 1,
            XgTextureDimension::Tex3D => (desc.depth_or_array_size >> mip).max(1),
        };
        let blocks_x = u64::from(mw.div_ceil(bw));
        let blocks_y = u64::from(mh.div_ceil(bh));
        let raw_row = blocks_x.saturating_mul(u64::from(bpb));
        let row_pitch_bytes = align_up(raw_row, XG_ROW_PITCH_ALIGNMENT);
        let slice_pitch_bytes = row_pitch_bytes.saturating_mul(blocks_y);
        let mip_bytes = slice_pitch_bytes.saturating_mul(u64::from(md));
        let aligned_mip_offset = align_up(running_offset, 512);
        mips.push(XgMipLevelLayout {
            mip_level: mip,
            width: mw,
            height: mh,
            depth: md,
            offset_bytes: aligned_mip_offset,
            row_pitch_bytes,
            slice_pitch_bytes,
            size_bytes: mip_bytes,
        });
        running_offset = aligned_mip_offset.saturating_add(mip_bytes);
    }

    let array_slices = match desc.dimension {
        XgTextureDimension::Tex2D => u64::from(desc.depth_or_array_size),
        XgTextureDimension::Tex3D => 1,
    };
    let raw_total = running_offset.saturating_mul(array_slices);
    let eligible_for_4kib_pool = desc.dimension == XgTextureDimension::Tex2D
        && desc.depth_or_array_size == 1
        && !desc.allow_display
        && !desc.format.is_depth()
        && raw_total <= SMALL_TEX_MAX_BYTES;

    let swizzle_mode = if desc.format.is_depth() {
        XgSwizzleMode::Depth64KB
    } else if desc.dimension == XgTextureDimension::Tex3D {
        XgSwizzleMode::Volume64KB
    } else if desc.allow_display {
        XgSwizzleMode::Displayable64KB
    } else if eligible_for_4kib_pool {
        XgSwizzleMode::Standard4KB
    } else {
        XgSwizzleMode::Standard64KB
    };

    let base_alignment_bytes = swizzle_mode.base_alignment_bytes();
    let total_size_bytes = align_up(raw_total, base_alignment_bytes);
    let saved_vs_64kib_bytes = if eligible_for_4kib_pool {
        XG_STANDARD_TILE_BYTES.saturating_sub(total_size_bytes)
    } else {
        0
    };

    Ok(XgTextureLayout {
        swizzle_mode,
        base_alignment_bytes,
        total_size_bytes,
        eligible_for_4kib_pool,
        saved_vs_64kib_bytes,
        mips,
    })
}

#[must_use]
const fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use rexs_rhi::SmallTexSlabSize;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-xg-layout",
            "ReXS",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn computes_2d_3d_bcn_layouts_and_connects_4kib_pool() {
        let rec = test_recorder();
        let mut xg = XgLayoutRuntime::new();
        let mut pool = SmallTexturePool::new(SmallTexSlabSize::Slab2MiB, true);

        let small_desc = XgTextureDesc {
            dimension: XgTextureDimension::Tex2D,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: XgFormat::R8G8B8A8Unorm,
            allow_display: false,
            allow_render_target: false,
            allow_unordered_access: false,
        };
        let mode = xg
            .suggest_swizzle_mode(&small_desc, &rec)
            .expect("suggest mode");
        assert_eq!(mode, XgSwizzleMode::Standard4KB);

        let (handle, layout) = xg
            .create_texture_computer(&small_desc, &rec)
            .expect("create computer");
        assert!(layout.eligible_for_4kib_pool);
        assert_eq!(layout.base_alignment_bytes, 4096);
        assert_eq!(layout.mips[0].row_pitch_bytes, 256);
        assert!(layout.saved_vs_64kib_bytes > 0);

        let alloc = xg
            .place_in_small_texture_pool(handle, &mut pool, Some(&rec))
            .expect("place in 4 KiB pool");
        assert!(alloc.pooled_4kib);
        assert_eq!(pool.hits(), 1);

        let bc7_desc = XgTextureDesc {
            dimension: XgTextureDimension::Tex2D,
            width: 512,
            height: 512,
            depth_or_array_size: 1,
            mip_levels: 4,
            format: XgFormat::Bc7Unorm,
            allow_display: false,
            allow_render_target: false,
            allow_unordered_access: false,
        };
        let (_, bc7_layout) = xg
            .create_texture_computer(&bc7_desc, &rec)
            .expect("bc7 layout");
        assert_eq!(bc7_layout.swizzle_mode, XgSwizzleMode::Standard64KB);
        assert_eq!(bc7_layout.mips.len(), 4);
        assert_eq!(bc7_layout.mips[0].row_pitch_bytes, 2048);

        let tex3d_desc = XgTextureDesc {
            dimension: XgTextureDimension::Tex3D,
            width: 64,
            height: 64,
            depth_or_array_size: 16,
            mip_levels: 3,
            format: XgFormat::R16G16B16A16Float,
            allow_display: false,
            allow_render_target: false,
            allow_unordered_access: true,
        };
        let (_, vol_layout) = xg
            .create_texture_computer(&tex3d_desc, &rec)
            .expect("3d layout");
        assert_eq!(vol_layout.swizzle_mode, XgSwizzleMode::Volume64KB);
        assert_eq!(vol_layout.mips[1].depth, 8);
        assert_eq!(rec.snapshot(16).rows_lost, 0);
    }
}
