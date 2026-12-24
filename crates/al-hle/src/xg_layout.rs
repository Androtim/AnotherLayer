//! Xbox Graphics texture layout & swizzle-mode computation shim (`xg_xs.dll`).
//!
//! Implements `XGCreateTextureComputer` and `XGSuggestSwizzleMode` for general 2D, 3D,
//! block-compressed (`BC1`/`BC3`/`BC5`/`BC7`), and uncompressed (`RGBA8`/`RGBA16F`/`RGBA32F`)
//! mipmap chains, computing D3D12-aligned row/slice pitches and connecting small textures
//! (`<= 64 KiB`) directly to `al_rhi::SmallTexturePool` 4 KiB sub-allocation.
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/reference/graphics/xg/xg
// Spec: https://microsoft.github.io/DirectX-Specs/d3d/D3D12SmallResources.html

use al_core::{AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_rhi::{
    SmallTextureAlloc, SmallTexturePool, SMALL_TEX_BLOCK_BYTES, SMALL_TEX_MAX_BYTES,
    STANDARD_TEXTURE_PLACEMENT_BYTES,
};
use std::collections::BTreeMap;

/// D3D12/XG linear texture row pitch alignment (256 bytes).
pub const XG_ROW_PITCH_ALIGNMENT: u64 = 256;
/// Standard placed texture alignment without 4 KiB small-resource packing (64 KiB).
pub const XG_STANDARD_TILE_BYTES: u64 = STANDARD_TEXTURE_PLACEMENT_BYTES;
/// Maximum supported mipmap chain depth for 32-bit texture dimensions.
const MAX_XG_MIP_LEVELS: u32 = 32;
/// Maximum linear/tiled staging buffer size for pure-CPU swizzle conversion (256 MiB).
const MAX_XG_SWIZZLE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum live texture address computers tracked by [`XgLayoutRuntime`].
pub const MAX_XG_COMPUTERS: usize = 4_096;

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

    /// Maps common Windows `DXGI_FORMAT` values to [`XgFormat`].
    #[must_use]
    pub const fn from_dxgi_format(dxgi: u32) -> Option<Self> {
        match dxgi {
            2..=4 => Some(Self::R32G32B32A32Float),
            10..=14 => Some(Self::R16G16B16A16Float),
            27..=32 => Some(Self::R8G8B8A8Unorm),
            40 => Some(Self::D32Float),
            61 => Some(Self::R8Unorm),
            71 | 72 => Some(Self::Bc1Unorm),
            77 | 78 => Some(Self::Bc3Unorm),
            80 | 81 => Some(Self::Bc5Unorm),
            87 | 91 => Some(Self::B8G8R8A8Unorm),
            98 | 99 => Some(Self::Bc7Unorm),
            _ => None,
        }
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
#[derive(Debug)]
pub struct XgLayoutRuntime {
    next_id: u64,
    computers: BTreeMap<XgComputerHandle, XgTextureLayout>,
}

impl Default for XgLayoutRuntime {
    fn default() -> Self {
        Self::new()
    }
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
    ) -> Result<XgSwizzleMode, AlError> {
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
    ) -> Result<(XgComputerHandle, XgTextureLayout), AlError> {
        if self.computers.len() >= MAX_XG_COMPUTERS {
            return Err(AlError::invalid_input(
                "hle::xg_layout",
                format!("XGCreateTextureComputer limit {MAX_XG_COMPUTERS} reached"),
            ));
        }
        let layout = compute_texture_layout(desc)?;
        let mut id = self.next_id;
        if id == 0 {
            id = 1;
        }
        while self.computers.contains_key(&XgComputerHandle(id)) {
            id = id.wrapping_add(1);
            if id == 0 {
                id = 1;
            }
        }
        let handle = XgComputerHandle(id);
        self.next_id = id.wrapping_add(1).max(1);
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

    /// Places a small texture (`<= 64 KiB`) computed by `XGCreateTextureComputer` into `al_rhi::SmallTexturePool`.
    pub fn place_in_small_texture_pool(
        &self,
        handle: XgComputerHandle,
        pool: &mut SmallTexturePool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<SmallTextureAlloc, AlError> {
        let layout = self.computers.get(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::xg_layout",
                format!("unknown XgComputerHandle {}", handle.0),
            )
        })?;
        if !layout.eligible_for_4kib_pool {
            return Err(AlError::invalid_input(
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
pub fn compute_texture_layout(desc: &XgTextureDesc) -> Result<XgTextureLayout, AlError> {
    if desc.width == 0 || desc.height == 0 || desc.depth_or_array_size == 0 || desc.mip_levels == 0
    {
        return Err(AlError::invalid_input(
            "hle::xg_layout",
            "texture dimensions and mip_levels must be > 0",
        ));
    }
    if desc.mip_levels > MAX_XG_MIP_LEVELS {
        return Err(AlError::invalid_input(
            "hle::xg_layout",
            format!(
                "mip_levels {} exceeds max {MAX_XG_MIP_LEVELS}",
                desc.mip_levels
            ),
        ));
    }

    let (bw, bh, bpb) = desc.format.block_metrics();
    let mut mips = Vec::with_capacity(desc.mip_levels as usize);
    let mut running_offset = 0u64;

    for mip in 0..desc.mip_levels {
        let mw = desc.width.checked_shr(mip).unwrap_or(0).max(1);
        let mh = desc.height.checked_shr(mip).unwrap_or(0).max(1);
        let md = match desc.dimension {
            XgTextureDimension::Tex2D => 1,
            XgTextureDimension::Tex3D => desc
                .depth_or_array_size
                .checked_shr(mip)
                .unwrap_or(0)
                .max(1),
        };
        let blocks_x = u64::from(mw.div_ceil(bw));
        let blocks_y = u64::from(mh.div_ceil(bh));
        let raw_row = blocks_x
            .checked_mul(u64::from(bpb))
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "row byte size overflow"))?;
        let row_pitch_bytes = checked_align_up(raw_row, XG_ROW_PITCH_ALIGNMENT)
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "row pitch align overflow"))?;
        let slice_pitch_bytes = row_pitch_bytes
            .checked_mul(blocks_y)
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "slice pitch overflow"))?;
        let mip_bytes = slice_pitch_bytes
            .checked_mul(u64::from(md))
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "mip byte size overflow"))?;
        let aligned_mip_offset = checked_align_up(running_offset, 512)
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "mip offset align overflow"))?;
        let next_offset = aligned_mip_offset
            .checked_add(mip_bytes)
            .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "mip chain offset overflow"))?;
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
        running_offset = next_offset;
    }

    let array_slices = match desc.dimension {
        XgTextureDimension::Tex2D => u64::from(desc.depth_or_array_size),
        XgTextureDimension::Tex3D => 1,
    };
    let raw_total = running_offset
        .checked_mul(array_slices)
        .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "texture array size overflow"))?;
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
    let total_size_bytes = checked_align_up(raw_total, base_alignment_bytes)
        .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "total size align overflow"))?;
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
const fn checked_align_up(val: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

fn morton_2d(x: u32, y: u32) -> u32 {
    let mut mx = x & 0xFFFF;
    let mut my = y & 0xFFFF;
    mx = (mx | (mx << 8)) & 0x00FF_00FF;
    mx = (mx | (mx << 4)) & 0x0F0F_0F0F;
    mx = (mx | (mx << 2)) & 0x3333_3333;
    mx = (mx | (mx << 1)) & 0x5555_5555;
    my = (my | (my << 8)) & 0x00FF_00FF;
    my = (my | (my << 4)) & 0x0F0F_0F0F;
    my = (my | (my << 2)) & 0x3333_3333;
    my = (my | (my << 1)) & 0x5555_5555;
    mx | (my << 1)
}

fn xg_swizzle_copy(
    desc: &XgTextureDesc,
    layout: &XgTextureLayout,
    mip_level: u32,
    src: &[u8],
    encode_to_tiled: bool,
) -> Result<Vec<u8>, AlError> {
    let mip = layout.mips.get(mip_level as usize).ok_or_else(|| {
        AlError::invalid_input("hle::xg_layout", format!("invalid mip {mip_level}"))
    })?;
    let (bw, bh, bpb) = desc.format.block_metrics();
    let bpw = usize::try_from(mip.width.div_ceil(bw).max(1))
        .map_err(|_| AlError::invalid_input("hle::xg_layout", "block width overflow"))?;
    let bph = usize::try_from(mip.height.div_ceil(bh).max(1))
        .map_err(|_| AlError::invalid_input("hle::xg_layout", "block height overflow"))?;
    let elem = bpb as usize;
    let linear_len = bpw
        .checked_mul(bph)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "linear mip size overflow"))?;
    let mip_size_usize = usize::try_from(mip.size_bytes)
        .map_err(|_| AlError::invalid_input("hle::xg_layout", "tiled mip size overflow"))?;
    let tiled_len = mip_size_usize.max(linear_len);
    let tile_w = 8usize;
    let tile_h = 8usize;
    let tiles_x = bpw.div_ceil(tile_w).max(1);
    let tiles_y = bph.div_ceil(tile_h).max(1);
    let tile_bytes = tile_w
        .checked_mul(tile_h)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "tile byte size overflow"))?;
    let tiled_capacity = tiles_x
        .checked_mul(tiles_y)
        .and_then(|t| t.checked_mul(tile_bytes))
        .ok_or_else(|| AlError::invalid_input("hle::xg_layout", "tiled capacity overflow"))?;
    let req_bytes = if encode_to_tiled {
        tiled_len.max(tiled_capacity)
    } else {
        linear_len
    };
    if req_bytes > MAX_XG_SWIZZLE_BYTES {
        return Err(AlError::invalid_input(
            "hle::xg_layout",
            format!("swizzle buffer {req_bytes} B exceeds max {MAX_XG_SWIZZLE_BYTES} B"),
        ));
    }
    let mut out = vec![0u8; req_bytes];
    for by in 0..bph {
        for bx in 0..bpw {
            let Some(lin_off) = by
                .checked_mul(bpw)
                .and_then(|row| row.checked_add(bx))
                .and_then(|idx| idx.checked_mul(elem))
            else {
                continue;
            };
            let Some(lin_end) = lin_off.checked_add(elem) else {
                continue;
            };
            let tx = bx / tile_w;
            let ty = by / tile_h;
            let lx = (bx % tile_w) as u32;
            let ly = (by % tile_h) as u32;
            let swiz_idx = morton_2d(lx, ly) as usize;
            let Some(tiled_off) = ty
                .checked_mul(tiles_x)
                .and_then(|row| row.checked_add(tx))
                .and_then(|tile| tile.checked_mul(tile_bytes))
                .and_then(|base| base.checked_add(swiz_idx.saturating_mul(elem)))
            else {
                continue;
            };
            let Some(tiled_end) = tiled_off.checked_add(elem) else {
                continue;
            };
            if encode_to_tiled {
                if lin_end <= src.len() && tiled_end <= out.len() {
                    out[tiled_off..tiled_end].copy_from_slice(&src[lin_off..lin_end]);
                }
            } else if tiled_end <= src.len() && lin_end <= out.len() {
                out[lin_off..lin_end].copy_from_slice(&src[tiled_off..tiled_end]);
            }
        }
    }
    Ok(out)
}

/// Converts tightly packed linear texel/block bytes of a mip into XG 8x8 Morton-swizzled layout.
pub fn tile_linear_to_xg_64kb(
    desc: &XgTextureDesc,
    layout: &XgTextureLayout,
    mip_level: u32,
    linear_src: &[u8],
) -> Result<Vec<u8>, AlError> {
    xg_swizzle_copy(desc, layout, mip_level, linear_src, true)
}

/// Converts XG 8x8 Morton-swizzled mip bytes back into tightly packed linear texel/block rows.
pub fn untile_xg_64kb_to_linear(
    desc: &XgTextureDesc,
    layout: &XgTextureLayout,
    mip_level: u32,
    tiled_src: &[u8],
) -> Result<Vec<u8>, AlError> {
    xg_swizzle_copy(desc, layout, mip_level, tiled_src, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::SmallTexSlabSize;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-xg-layout",
            "AnotherLayer",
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

    fn desc(
        dimension: XgTextureDimension,
        (width, height, depth): (u32, u32, u32),
        mip_levels: u32,
        format: XgFormat,
    ) -> XgTextureDesc {
        XgTextureDesc {
            dimension,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels,
            format,
            allow_display: false,
            allow_render_target: false,
            allow_unordered_access: false,
        }
    }

    /// Independent row-size reference: `ceil(w / 4)` 4x4 blocks of 16 B, rounded up to 256 B.
    fn bc_row_pitch_ref(width: u32) -> u64 {
        // Spec: https://learn.microsoft.com/windows/win32/direct3d11/texture-block-compression-in-direct3d-11
        // (BC5/BC7: 4x4 texel blocks, 128 bits = 16 bytes per block)
        let blocks = u64::from(width.div_ceil(4));
        (blocks * 16).div_ceil(XG_ROW_PITCH_ALIGNMENT) * XG_ROW_PITCH_ALIGNMENT
    }

    #[test]
    fn bc5_bc7_odd_mip_chains_keep_row_pitch_aligned_down_to_1x1() {
        for format in [XgFormat::Bc5Unorm, XgFormat::Bc7Unorm] {
            // 257x129 has a full chain of 9 levels (257 -> 1).
            let layout =
                compute_texture_layout(&desc(XgTextureDimension::Tex2D, (257, 129, 1), 9, format))
                    .expect("layout");
            assert_eq!(layout.mips.len(), 9);
            let last = layout.mips.last().expect("last mip");
            assert_eq!((last.width, last.height), (1, 1));

            for mip in &layout.mips {
                assert_eq!(
                    mip.row_pitch_bytes % XG_ROW_PITCH_ALIGNMENT,
                    0,
                    "{format:?} mip {} row pitch not 256 B aligned",
                    mip.mip_level
                );
                assert_eq!(mip.row_pitch_bytes, bc_row_pitch_ref(mip.width));
                // Block rounding: a partial block still occupies a whole block row.
                let block_rows = u64::from(mip.height.div_ceil(4));
                assert_eq!(mip.slice_pitch_bytes, mip.row_pitch_bytes * block_rows);
                assert_eq!(mip.size_bytes, mip.slice_pitch_bytes);
                assert_eq!(mip.offset_bytes % 512, 0);
            }
            // Offsets never overlap.
            for pair in layout.mips.windows(2) {
                assert!(pair[1].offset_bytes >= pair[0].offset_bytes + pair[0].size_bytes);
            }
        }
    }

    #[test]
    fn bc_non_power_of_two_dimensions_round_up_to_whole_blocks() {
        for (w, h) in [(1, 1), (3, 3), (5, 7), (13, 9), (255, 255), (1023, 17)] {
            for format in [XgFormat::Bc5Unorm, XgFormat::Bc7Unorm] {
                let layout =
                    compute_texture_layout(&desc(XgTextureDimension::Tex2D, (w, h, 1), 1, format))
                        .expect("layout");
                let mip = &layout.mips[0];
                assert_eq!(mip.row_pitch_bytes % XG_ROW_PITCH_ALIGNMENT, 0);
                assert_eq!(mip.row_pitch_bytes, bc_row_pitch_ref(w));
                assert_eq!(
                    mip.size_bytes,
                    mip.row_pitch_bytes * u64::from(h.div_ceil(4))
                );
            }
        }
    }

    #[test]
    fn tex3d_multi_mip_slice_pitch_and_total_bytes() {
        // 64x32x16 RGBA8, 5 mips: 64x32x16, 32x16x8, 16x8x4, 8x4x2, 4x2x1.
        let layout = compute_texture_layout(&desc(
            XgTextureDimension::Tex3D,
            (64, 32, 16),
            5,
            XgFormat::R8G8B8A8Unorm,
        ))
        .expect("layout");
        assert_eq!(layout.swizzle_mode, XgSwizzleMode::Volume64KB);
        assert!(!layout.eligible_for_4kib_pool);
        assert_eq!(layout.saved_vs_64kib_bytes, 0);

        let expected_depths = [16u32, 8, 4, 2, 1];
        let mut running = 0u64;
        for (mip, depth) in layout.mips.iter().zip(expected_depths) {
            let row = (u64::from(mip.width) * 4).div_ceil(256) * 256;
            let slice = row * u64::from(mip.height);
            assert_eq!(mip.depth, depth);
            assert_eq!(mip.row_pitch_bytes, row);
            assert_eq!(mip.slice_pitch_bytes, slice);
            assert_eq!(mip.size_bytes, slice * u64::from(depth));
            let offset = running.div_ceil(512) * 512;
            assert_eq!(mip.offset_bytes, offset);
            running = offset + mip.size_bytes;
        }
        // A volume is one allocation (no array multiplier), rounded to the 64 KiB tile.
        assert_eq!(
            layout.total_size_bytes,
            running.div_ceil(XG_STANDARD_TILE_BYTES) * XG_STANDARD_TILE_BYTES
        );
        assert_eq!(layout.base_alignment_bytes, XG_STANDARD_TILE_BYTES);
    }

    #[test]
    fn small_mip_tails_pack_into_4kib_slabs_with_no_rows_lost() {
        let rec = test_recorder();
        let mut xg = XgLayoutRuntime::new();
        let mut pool = SmallTexturePool::new(SmallTexSlabSize::Slab2MiB, true);

        // 64x64 BC7 with 7 mips is far below 64 KiB and must take the small path.
        let small = desc(
            XgTextureDimension::Tex2D,
            (64, 64, 1),
            7,
            XgFormat::Bc7Unorm,
        );
        let mut allocs = Vec::new();
        for _ in 0..8 {
            let (handle, layout) = xg.create_texture_computer(&small, &rec).expect("create");
            assert!(layout.eligible_for_4kib_pool);
            assert_eq!(layout.swizzle_mode, XgSwizzleMode::Standard4KB);
            assert_eq!(layout.total_size_bytes % SMALL_TEX_BLOCK_BYTES, 0);
            assert!(layout.total_size_bytes <= SMALL_TEX_MAX_BYTES);
            let alloc = xg
                .place_in_small_texture_pool(handle, &mut pool, Some(&rec))
                .expect("pool place");
            assert!(alloc.pooled_4kib);
            assert_eq!(alloc.allocated_bytes % SMALL_TEX_BLOCK_BYTES, 0);
            assert!(alloc.saved_alignment_bytes > 0);
            allocs.push(alloc);
        }
        assert_eq!(pool.hits(), 8);
        // Distinct, non-overlapping ranges inside the slab.
        let mut ranges: Vec<(u64, u64, u64)> = allocs
            .iter()
            .map(|a| (a.slab_id, a.offset_in_slab, a.allocated_bytes))
            .collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[0].0 == pair[1].0 {
                assert!(pair[0].1 + pair[0].2 <= pair[1].1, "slab ranges overlap");
            }
        }

        // A texture above 64 KiB must be refused by the small-texture pool.
        let big = desc(
            XgTextureDimension::Tex2D,
            (512, 512, 1),
            1,
            XgFormat::Bc7Unorm,
        );
        let (big_handle, big_layout) = xg.create_texture_computer(&big, &rec).expect("big");
        assert!(!big_layout.eligible_for_4kib_pool);
        assert!(xg
            .place_in_small_texture_pool(big_handle, &mut pool, Some(&rec))
            .is_err());
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn xg_64kb_tile_and_untile_roundtrip_is_bit_exact() {
        let d = desc(
            XgTextureDimension::Tex2D,
            (64, 64, 1),
            1,
            XgFormat::R8G8B8A8Unorm,
        );
        let layout = compute_texture_layout(&d).expect("XG layout");
        let linear: Vec<u8> = (0..(64 * 64 * 4))
            .map(|i| ((i * 37 + 13) & 0xFF) as u8)
            .collect();
        let tiled = tile_linear_to_xg_64kb(&d, &layout, 0, &linear).expect("tile");
        let detiled = untile_xg_64kb_to_linear(&d, &layout, 0, &tiled).expect("untile");
        assert_eq!(detiled, linear);
    }
}
