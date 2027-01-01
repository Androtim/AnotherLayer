//! D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`) to Vulkan 1.3/1.4
//! Synchronization2 (`VK_KHR_synchronization2`) pure-Rust translator.
//!
//! Covers:
//! - Exact D3D12 Enhanced Barrier enums, bitflags, and `#[repr(C)]` ABI structures
//!   (`D3D12_BARRIER_SYNC`, `D3D12_BARRIER_ACCESS`, `D3D12_BARRIER_LAYOUT`,
//!   `D3D12_BARRIER_TYPE`, `D3D12_BARRIER_SUBRESOURCE_RANGE`,
//!   `D3D12_TEXTURE_BARRIER_FLAGS`, `D3D12_GLOBAL_BARRIER`, `D3D12_TEXTURE_BARRIER`,
//!   `D3D12_BUFFER_BARRIER`, `D3D12_BARRIER_GROUP`).
//! - Vulkan 1.3/1.4 Synchronization2 `#[repr(C)]` FFI-ready structures and bitflags
//!   (`VkPipelineStageFlags2`, `VkAccessFlags2`, `VkImageLayout`, `VkMemoryBarrier2`,
//!   `VkBufferMemoryBarrier2`, `VkImageMemoryBarrier2`, `VkDependencyInfo`).
//! - Strict Vulkan Synchronization2 validation and sanitization (stripping
//!   incompatible access bits when `stage == NONE` or `layout == UNDEFINED`, forcing
//!   `oldLayout = UNDEFINED` on `D3D12_TEXTURE_BARRIER_FLAG_DISCARD`, and safely
//!   lowering `UNDEFINED -> UNDEFINED` memory-access-only texture barriers).
//! - Split barrier (`D3D12_BARRIER_SYNC_SPLIT`) Begin/End pairing and unmatched flush.
//! - Barrier batch coalescing (`coalesce_barriers`) that drops redundant read-to-read
//!   no-op barriers and merges adjacent global memory barriers.

// Spec: https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_synchronization2.html

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::ptr;

/// Macro defining a `#[repr(transparent)]` bitflag wrapper with `const` bitwise helpers.
macro_rules! define_bitflags {
    ($name:ident, $inner:ty, $doc:literal) => {
        #[doc = $doc]
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $name(pub $inner);

        impl $name {
            pub const EMPTY: Self = Self(0);

            #[inline]
            #[must_use]
            pub const fn from_bits_retain(bits: $inner) -> Self {
                Self(bits)
            }

            #[inline]
            #[must_use]
            pub const fn bits(self) -> $inner {
                self.0
            }

            #[inline]
            #[must_use]
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            #[inline]
            #[must_use]
            pub const fn contains(self, other: Self) -> bool {
                (self.0 & other.0) == other.0
            }

            #[inline]
            #[must_use]
            pub const fn intersects(self, other: Self) -> bool {
                (self.0 & other.0) != 0
            }

            #[inline]
            #[must_use]
            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }

            #[inline]
            #[must_use]
            pub const fn intersection(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }

            #[inline]
            #[must_use]
            pub const fn difference(self, other: Self) -> Self {
                Self(self.0 & !other.0)
            }
        }

        impl BitOr for $name {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }

        impl BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl BitAnd for $name {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }

        impl BitAndAssign for $name {
            #[inline]
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }

        impl BitXor for $name {
            type Output = Self;
            #[inline]
            fn bitxor(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }

        impl BitXorAssign for $name {
            #[inline]
            fn bitxor_assign(&mut self, rhs: Self) {
                self.0 ^= rhs.0;
            }
        }

        impl Not for $name {
            type Output = Self;
            #[inline]
            fn not(self) -> Self {
                Self(!self.0)
            }
        }

        impl From<$inner> for $name {
            #[inline]
            fn from(bits: $inner) -> Self {
                Self(bits)
            }
        }

        impl From<$name> for $inner {
            #[inline]
            fn from(flags: $name) -> Self {
                flags.0
            }
        }
    };
}

// ============================================================================
// 1. D3D12 Enhanced Barriers ABI Definitions
// ============================================================================

/// Sentinel subresource index targeting all subresources (`D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`).
pub const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xffff_ffff;

define_bitflags!(
    D3d12BarrierSync,
    u32,
    "D3D12 Enhanced Barrier execution synchronization scope (`D3D12_BARRIER_SYNC`)."
);

impl D3d12BarrierSync {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(0x1);
    pub const DRAW: Self = Self(0x2);
    pub const INDEX_INPUT: Self = Self(0x4);
    pub const VERTEX_SHADING: Self = Self(0x8);
    pub const PIXEL_SHADING: Self = Self(0x10);
    pub const DEPTH_STENCIL: Self = Self(0x20);
    pub const RENDER_TARGET: Self = Self(0x40);
    pub const COMPUTE_SHADING: Self = Self(0x80);
    pub const RAYTRACING: Self = Self(0x100);
    pub const COPY: Self = Self(0x200);
    pub const RESOLVE: Self = Self(0x400);
    pub const EXECUTE_INDIRECT: Self = Self(0x800);
    pub const PREDICATION: Self = Self(0x800);
    pub const ALL_SHADING: Self = Self(0x1000);
    pub const NON_PIXEL_SHADING: Self = Self(0x2000);
    pub const EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO: Self = Self(0x4000);
    pub const CLEAR_UNORDERED_ACCESS_VIEW: Self = Self(0x8000);
    pub const VIDEO_DECODE: Self = Self(0x10_0000);
    pub const VIDEO_PROCESS: Self = Self(0x20_0000);
    pub const VIDEO_ENCODE: Self = Self(0x40_0000);
    pub const BUILD_RAYTRACING_ACCELERATION_STRUCTURE: Self = Self(0x80_0000);
    pub const COPY_RAYTRACING_ACCELERATION_STRUCTURE: Self = Self(0x100_0000);
    pub const CONVERT_LINEAR_ALGEBRA_MATRIX: Self = Self(0x2000_0000);
    pub const SPLIT: Self = Self(0x8000_0000);
}

pub const D3D12_BARRIER_SYNC_NONE: D3d12BarrierSync = D3d12BarrierSync::NONE;
pub const D3D12_BARRIER_SYNC_ALL: D3d12BarrierSync = D3d12BarrierSync::ALL;
pub const D3D12_BARRIER_SYNC_DRAW: D3d12BarrierSync = D3d12BarrierSync::DRAW;
pub const D3D12_BARRIER_SYNC_INDEX_INPUT: D3d12BarrierSync = D3d12BarrierSync::INDEX_INPUT;
pub const D3D12_BARRIER_SYNC_VERTEX_SHADING: D3d12BarrierSync = D3d12BarrierSync::VERTEX_SHADING;
pub const D3D12_BARRIER_SYNC_PIXEL_SHADING: D3d12BarrierSync = D3d12BarrierSync::PIXEL_SHADING;
pub const D3D12_BARRIER_SYNC_DEPTH_STENCIL: D3d12BarrierSync = D3d12BarrierSync::DEPTH_STENCIL;
pub const D3D12_BARRIER_SYNC_RENDER_TARGET: D3d12BarrierSync = D3d12BarrierSync::RENDER_TARGET;
pub const D3D12_BARRIER_SYNC_COMPUTE_SHADING: D3d12BarrierSync = D3d12BarrierSync::COMPUTE_SHADING;
pub const D3D12_BARRIER_SYNC_RAYTRACING: D3d12BarrierSync = D3d12BarrierSync::RAYTRACING;
pub const D3D12_BARRIER_SYNC_COPY: D3d12BarrierSync = D3d12BarrierSync::COPY;
pub const D3D12_BARRIER_SYNC_RESOLVE: D3d12BarrierSync = D3d12BarrierSync::RESOLVE;
pub const D3D12_BARRIER_SYNC_EXECUTE_INDIRECT: D3d12BarrierSync =
    D3d12BarrierSync::EXECUTE_INDIRECT;
pub const D3D12_BARRIER_SYNC_PREDICATION: D3d12BarrierSync = D3d12BarrierSync::PREDICATION;
pub const D3D12_BARRIER_SYNC_ALL_SHADING: D3d12BarrierSync = D3d12BarrierSync::ALL_SHADING;
pub const D3D12_BARRIER_SYNC_NON_PIXEL_SHADING: D3d12BarrierSync =
    D3d12BarrierSync::NON_PIXEL_SHADING;
pub const D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO:
    D3d12BarrierSync = D3d12BarrierSync::EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO;
pub const D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW: D3d12BarrierSync =
    D3d12BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW;
pub const D3D12_BARRIER_SYNC_VIDEO_DECODE: D3d12BarrierSync = D3d12BarrierSync::VIDEO_DECODE;
pub const D3D12_BARRIER_SYNC_VIDEO_PROCESS: D3d12BarrierSync = D3d12BarrierSync::VIDEO_PROCESS;
pub const D3D12_BARRIER_SYNC_VIDEO_ENCODE: D3d12BarrierSync = D3d12BarrierSync::VIDEO_ENCODE;
pub const D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE: D3d12BarrierSync =
    D3d12BarrierSync::BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
pub const D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE: D3d12BarrierSync =
    D3d12BarrierSync::COPY_RAYTRACING_ACCELERATION_STRUCTURE;
pub const D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX: D3d12BarrierSync =
    D3d12BarrierSync::CONVERT_LINEAR_ALGEBRA_MATRIX;
pub const D3D12_BARRIER_SYNC_SPLIT: D3d12BarrierSync = D3d12BarrierSync::SPLIT;

define_bitflags!(
    D3d12BarrierAccess,
    u32,
    "D3D12 Enhanced Barrier memory access scope (`D3D12_BARRIER_ACCESS`)."
);

impl D3d12BarrierAccess {
    pub const COMMON: Self = Self(0);
    pub const VERTEX_BUFFER: Self = Self(0x1);
    pub const CONSTANT_BUFFER: Self = Self(0x2);
    pub const INDEX_BUFFER: Self = Self(0x4);
    pub const RENDER_TARGET: Self = Self(0x8);
    pub const UNORDERED_ACCESS: Self = Self(0x10);
    pub const DEPTH_STENCIL_WRITE: Self = Self(0x20);
    pub const DEPTH_STENCIL_READ: Self = Self(0x40);
    pub const SHADER_RESOURCE: Self = Self(0x80);
    pub const STREAM_OUTPUT: Self = Self(0x100);
    pub const INDIRECT_ARGUMENT: Self = Self(0x200);
    pub const PREDICATION: Self = Self(0x200);
    pub const COPY_DEST: Self = Self(0x400);
    pub const COPY_SOURCE: Self = Self(0x800);
    pub const RESOLVE_DEST: Self = Self(0x1000);
    pub const RESOLVE_SOURCE: Self = Self(0x2000);
    pub const RAYTRACING_ACCELERATION_STRUCTURE_READ: Self = Self(0x4000);
    pub const RAYTRACING_ACCELERATION_STRUCTURE_WRITE: Self = Self(0x8000);
    pub const SHADING_RATE_SOURCE: Self = Self(0x1_0000);
    pub const VIDEO_DECODE_READ: Self = Self(0x2_0000);
    pub const VIDEO_DECODE_WRITE: Self = Self(0x4_0000);
    pub const VIDEO_PROCESS_READ: Self = Self(0x8_0000);
    pub const VIDEO_PROCESS_WRITE: Self = Self(0x10_0000);
    pub const VIDEO_ENCODE_READ: Self = Self(0x20_0000);
    pub const VIDEO_ENCODE_WRITE: Self = Self(0x40_0000);
    pub const GLOBAL: Self = Self(0x4000_0000);
    pub const NO_ACCESS: Self = Self(0x8000_0000);
}

pub const D3D12_BARRIER_ACCESS_COMMON: D3d12BarrierAccess = D3d12BarrierAccess::COMMON;
pub const D3D12_BARRIER_ACCESS_VERTEX_BUFFER: D3d12BarrierAccess =
    D3d12BarrierAccess::VERTEX_BUFFER;
pub const D3D12_BARRIER_ACCESS_CONSTANT_BUFFER: D3d12BarrierAccess =
    D3d12BarrierAccess::CONSTANT_BUFFER;
pub const D3D12_BARRIER_ACCESS_INDEX_BUFFER: D3d12BarrierAccess = D3d12BarrierAccess::INDEX_BUFFER;
pub const D3D12_BARRIER_ACCESS_RENDER_TARGET: D3d12BarrierAccess =
    D3d12BarrierAccess::RENDER_TARGET;
pub const D3D12_BARRIER_ACCESS_UNORDERED_ACCESS: D3d12BarrierAccess =
    D3d12BarrierAccess::UNORDERED_ACCESS;
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE: D3d12BarrierAccess =
    D3d12BarrierAccess::DEPTH_STENCIL_WRITE;
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ: D3d12BarrierAccess =
    D3d12BarrierAccess::DEPTH_STENCIL_READ;
pub const D3D12_BARRIER_ACCESS_SHADER_RESOURCE: D3d12BarrierAccess =
    D3d12BarrierAccess::SHADER_RESOURCE;
pub const D3D12_BARRIER_ACCESS_STREAM_OUTPUT: D3d12BarrierAccess =
    D3d12BarrierAccess::STREAM_OUTPUT;
pub const D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT: D3d12BarrierAccess =
    D3d12BarrierAccess::INDIRECT_ARGUMENT;
pub const D3D12_BARRIER_ACCESS_PREDICATION: D3d12BarrierAccess = D3d12BarrierAccess::PREDICATION;
pub const D3D12_BARRIER_ACCESS_COPY_DEST: D3d12BarrierAccess = D3d12BarrierAccess::COPY_DEST;
pub const D3D12_BARRIER_ACCESS_COPY_SOURCE: D3d12BarrierAccess = D3d12BarrierAccess::COPY_SOURCE;
pub const D3D12_BARRIER_ACCESS_RESOLVE_DEST: D3d12BarrierAccess = D3d12BarrierAccess::RESOLVE_DEST;
pub const D3D12_BARRIER_ACCESS_RESOLVE_SOURCE: D3d12BarrierAccess =
    D3d12BarrierAccess::RESOLVE_SOURCE;
pub const D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ: D3d12BarrierAccess =
    D3d12BarrierAccess::RAYTRACING_ACCELERATION_STRUCTURE_READ;
pub const D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE: D3d12BarrierAccess =
    D3d12BarrierAccess::RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
pub const D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE: D3d12BarrierAccess =
    D3d12BarrierAccess::SHADING_RATE_SOURCE;
pub const D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_DECODE_READ;
pub const D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_DECODE_WRITE;
pub const D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_PROCESS_READ;
pub const D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_PROCESS_WRITE;
pub const D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_ENCODE_READ;
pub const D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE: D3d12BarrierAccess =
    D3d12BarrierAccess::VIDEO_ENCODE_WRITE;
pub const D3D12_BARRIER_ACCESS_GLOBAL: D3d12BarrierAccess = D3d12BarrierAccess::GLOBAL;
pub const D3D12_BARRIER_ACCESS_NO_ACCESS: D3d12BarrierAccess = D3d12BarrierAccess::NO_ACCESS;

/// D3D12 Enhanced Barrier texture layout (`D3D12_BARRIER_LAYOUT`).
///
/// Represented as a transparent `u32` wrapper because `COMMON` and `PRESENT` share
/// discriminant `0`, and guest memory may supply arbitrary raw `u32` values. Note that
/// D3D12 defines `DIRECT_QUEUE_*` and `COMPUTE_QUEUE_*` queue-specific layouts; copy
/// queues use `COMMON`, `GENERIC_READ`, `COPY_SOURCE`, `COPY_DEST`, and `UNDEFINED`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct D3d12BarrierLayout(pub u32);

impl D3d12BarrierLayout {
    pub const UNDEFINED: Self = Self(0xffff_ffff);
    pub const COMMON: Self = Self(0);
    pub const PRESENT: Self = Self(0);
    pub const GENERIC_READ: Self = Self(1);
    pub const RENDER_TARGET: Self = Self(2);
    pub const UNORDERED_ACCESS: Self = Self(3);
    pub const DEPTH_STENCIL_WRITE: Self = Self(4);
    pub const DEPTH_STENCIL_READ: Self = Self(5);
    pub const SHADER_RESOURCE: Self = Self(6);
    pub const COPY_SOURCE: Self = Self(7);
    pub const COPY_DEST: Self = Self(8);
    pub const RESOLVE_SOURCE: Self = Self(9);
    pub const RESOLVE_DEST: Self = Self(10);
    pub const SHADING_RATE_SOURCE: Self = Self(11);
    pub const VIDEO_DECODE_READ: Self = Self(12);
    pub const VIDEO_DECODE_WRITE: Self = Self(13);
    pub const VIDEO_PROCESS_READ: Self = Self(14);
    pub const VIDEO_PROCESS_WRITE: Self = Self(15);
    pub const VIDEO_ENCODE_READ: Self = Self(16);
    pub const VIDEO_ENCODE_WRITE: Self = Self(17);
    pub const DIRECT_QUEUE_COMMON: Self = Self(18);
    pub const DIRECT_QUEUE_GENERIC_READ: Self = Self(19);
    pub const DIRECT_QUEUE_UNORDERED_ACCESS: Self = Self(20);
    pub const DIRECT_QUEUE_SHADER_RESOURCE: Self = Self(21);
    pub const DIRECT_QUEUE_COPY_SOURCE: Self = Self(22);
    pub const DIRECT_QUEUE_COPY_DEST: Self = Self(23);
    pub const COMPUTE_QUEUE_COMMON: Self = Self(24);
    pub const COMPUTE_QUEUE_GENERIC_READ: Self = Self(25);
    pub const COMPUTE_QUEUE_UNORDERED_ACCESS: Self = Self(26);
    pub const COMPUTE_QUEUE_SHADER_RESOURCE: Self = Self(27);
    pub const COMPUTE_QUEUE_COPY_SOURCE: Self = Self(28);
    pub const COMPUTE_QUEUE_COPY_DEST: Self = Self(29);
    pub const DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE: Self = Self(31);

    /// Returns `true` if this layout only permits read-only GPU accesses.
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(
            self,
            Self::GENERIC_READ
                | Self::DEPTH_STENCIL_READ
                | Self::SHADER_RESOURCE
                | Self::COPY_SOURCE
                | Self::RESOLVE_SOURCE
                | Self::SHADING_RATE_SOURCE
                | Self::VIDEO_DECODE_READ
                | Self::VIDEO_PROCESS_READ
                | Self::VIDEO_ENCODE_READ
                | Self::DIRECT_QUEUE_GENERIC_READ
                | Self::DIRECT_QUEUE_SHADER_RESOURCE
                | Self::DIRECT_QUEUE_COPY_SOURCE
                | Self::COMPUTE_QUEUE_GENERIC_READ
                | Self::COMPUTE_QUEUE_SHADER_RESOURCE
                | Self::COMPUTE_QUEUE_COPY_SOURCE
                | Self::DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE
        )
    }
}

pub const D3D12_BARRIER_LAYOUT_UNDEFINED: D3d12BarrierLayout = D3d12BarrierLayout::UNDEFINED;
pub const D3D12_BARRIER_LAYOUT_COMMON: D3d12BarrierLayout = D3d12BarrierLayout::COMMON;
pub const D3D12_BARRIER_LAYOUT_PRESENT: D3d12BarrierLayout = D3d12BarrierLayout::PRESENT;
pub const D3D12_BARRIER_LAYOUT_GENERIC_READ: D3d12BarrierLayout = D3d12BarrierLayout::GENERIC_READ;
pub const D3D12_BARRIER_LAYOUT_RENDER_TARGET: D3d12BarrierLayout =
    D3d12BarrierLayout::RENDER_TARGET;
pub const D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: D3d12BarrierLayout =
    D3d12BarrierLayout::UNORDERED_ACCESS;
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE: D3d12BarrierLayout =
    D3d12BarrierLayout::DEPTH_STENCIL_WRITE;
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::DEPTH_STENCIL_READ;
pub const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::SHADER_RESOURCE;
pub const D3D12_BARRIER_LAYOUT_COPY_SOURCE: D3d12BarrierLayout = D3d12BarrierLayout::COPY_SOURCE;
pub const D3D12_BARRIER_LAYOUT_COPY_DEST: D3d12BarrierLayout = D3d12BarrierLayout::COPY_DEST;
pub const D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::RESOLVE_SOURCE;
pub const D3D12_BARRIER_LAYOUT_RESOLVE_DEST: D3d12BarrierLayout = D3d12BarrierLayout::RESOLVE_DEST;
pub const D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::SHADING_RATE_SOURCE;
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_DECODE_READ;
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_DECODE_WRITE;
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_PROCESS_READ;
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_PROCESS_WRITE;
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_ENCODE_READ;
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE: D3d12BarrierLayout =
    D3d12BarrierLayout::VIDEO_ENCODE_WRITE;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_COMMON;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_GENERIC_READ;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_UNORDERED_ACCESS;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_SHADER_RESOURCE;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_COPY_SOURCE;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST: D3d12BarrierLayout =
    D3d12BarrierLayout::DIRECT_QUEUE_COPY_DEST;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_COMMON;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_GENERIC_READ;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_UNORDERED_ACCESS;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_SHADER_RESOURCE;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_COPY_SOURCE;
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST: D3d12BarrierLayout =
    D3d12BarrierLayout::COMPUTE_QUEUE_COPY_DEST;
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE:
    D3d12BarrierLayout = D3d12BarrierLayout::DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE;

/// D3D12 Enhanced Barrier group discriminant (`D3D12_BARRIER_TYPE`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum D3d12BarrierType {
    Global = 0,
    Texture = 1,
    Buffer = 2,
}

impl D3d12BarrierType {
    #[must_use]
    pub const fn try_from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Global),
            1 => Some(Self::Texture),
            2 => Some(Self::Buffer),
            _ => None,
        }
    }
}

pub const D3D12_BARRIER_TYPE_GLOBAL: u32 = 0;
pub const D3D12_BARRIER_TYPE_TEXTURE: u32 = 1;
pub const D3D12_BARRIER_TYPE_BUFFER: u32 = 2;

define_bitflags!(
    D3d12TextureBarrierFlags,
    u32,
    "D3D12 Enhanced Barrier texture flags (`D3D12_TEXTURE_BARRIER_FLAGS`)."
);

impl D3d12TextureBarrierFlags {
    pub const NONE: Self = Self(0);
    pub const DISCARD: Self = Self(0x1);
}

pub const D3D12_TEXTURE_BARRIER_FLAG_NONE: D3d12TextureBarrierFlags =
    D3d12TextureBarrierFlags::NONE;
pub const D3D12_TEXTURE_BARRIER_FLAG_DISCARD: D3d12TextureBarrierFlags =
    D3d12TextureBarrierFlags::DISCARD;

/// Subresource range selector (`D3D12_BARRIER_SUBRESOURCE_RANGE`).
///
/// When `num_mip_levels == 0`, `index_or_first_mip_level` is a flat subresource index (with
/// `0xffff_ffff` selecting all subresources). When `num_mip_levels > 0`, the remaining
/// fields specify contiguous mip, array slice, and plane ranges.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct D3d12BarrierSubresourceRange {
    pub index_or_first_mip_level: u32,
    pub num_mip_levels: u32,
    pub first_array_slice: u32,
    pub num_array_slices: u32,
    pub first_plane: u32,
    pub num_planes: u32,
}

impl D3d12BarrierSubresourceRange {
    #[must_use]
    pub const fn all() -> Self {
        Self {
            index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            num_mip_levels: 0,
            first_array_slice: 0,
            num_array_slices: 0,
            first_plane: 0,
            num_planes: 0,
        }
    }

    #[must_use]
    pub const fn single_subresource(subresource_index: u32) -> Self {
        Self {
            index_or_first_mip_level: subresource_index,
            num_mip_levels: 0,
            first_array_slice: 0,
            num_array_slices: 0,
            first_plane: 0,
            num_planes: 0,
        }
    }

    #[must_use]
    pub const fn range(
        first_mip_level: u32,
        num_mip_levels: u32,
        first_array_slice: u32,
        num_array_slices: u32,
        first_plane: u32,
        num_planes: u32,
    ) -> Self {
        Self {
            index_or_first_mip_level: first_mip_level,
            num_mip_levels,
            first_array_slice,
            num_array_slices,
            first_plane,
            num_planes,
        }
    }
}

/// Global memory access barrier (`D3D12_GLOBAL_BARRIER`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct D3d12GlobalBarrier {
    pub sync_before: D3d12BarrierSync,
    pub sync_after: D3d12BarrierSync,
    pub access_before: D3d12BarrierAccess,
    pub access_after: D3d12BarrierAccess,
}

/// Texture subresource barrier (`D3D12_TEXTURE_BARRIER`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct D3d12TextureBarrier {
    pub sync_before: D3d12BarrierSync,
    pub sync_after: D3d12BarrierSync,
    pub access_before: D3d12BarrierAccess,
    pub access_after: D3d12BarrierAccess,
    pub layout_before: D3d12BarrierLayout,
    pub layout_after: D3d12BarrierLayout,
    pub p_resource: *mut c_void,
    pub subresources: D3d12BarrierSubresourceRange,
    pub flags: D3d12TextureBarrierFlags,
}

impl Default for D3d12TextureBarrier {
    fn default() -> Self {
        Self {
            sync_before: D3d12BarrierSync::NONE,
            sync_after: D3d12BarrierSync::NONE,
            access_before: D3d12BarrierAccess::COMMON,
            access_after: D3d12BarrierAccess::COMMON,
            layout_before: D3d12BarrierLayout::UNDEFINED,
            layout_after: D3d12BarrierLayout::UNDEFINED,
            p_resource: ptr::null_mut(),
            subresources: D3d12BarrierSubresourceRange::all(),
            flags: D3d12TextureBarrierFlags::NONE,
        }
    }
}

/// Buffer memory barrier (`D3D12_BUFFER_BARRIER`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct D3d12BufferBarrier {
    pub sync_before: D3d12BarrierSync,
    pub sync_after: D3d12BarrierSync,
    pub access_before: D3d12BarrierAccess,
    pub access_after: D3d12BarrierAccess,
    pub p_resource: *mut c_void,
    pub offset: u64,
    pub size: u64,
}

impl Default for D3d12BufferBarrier {
    fn default() -> Self {
        Self {
            sync_before: D3d12BarrierSync::NONE,
            sync_after: D3d12BarrierSync::NONE,
            access_before: D3d12BarrierAccess::COMMON,
            access_after: D3d12BarrierAccess::COMMON,
            p_resource: ptr::null_mut(),
            offset: 0,
            size: u64::MAX,
        }
    }
}

/// Pointer union inside `D3D12_BARRIER_GROUP`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12BarrierGroupPtr {
    pub p_global_barriers: *const D3d12GlobalBarrier,
    pub p_texture_barriers: *const D3d12TextureBarrier,
    pub p_buffer_barriers: *const D3d12BufferBarrier,
    pub raw: *const c_void,
}

/// Typed barrier group passed to `ID3D12GraphicsCommandList7::Barrier` (`D3D12_BARRIER_GROUP`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12BarrierGroup {
    pub barrier_type: u32,
    pub num_barriers: u32,
    pub barriers: D3d12BarrierGroupPtr,
}

impl D3d12BarrierGroup {
    #[must_use]
    pub fn global(barriers: &[D3d12GlobalBarrier]) -> Self {
        Self {
            barrier_type: D3D12_BARRIER_TYPE_GLOBAL,
            num_barriers: barriers.len() as u32,
            barriers: D3d12BarrierGroupPtr {
                p_global_barriers: barriers.as_ptr(),
            },
        }
    }

    #[must_use]
    pub fn texture(barriers: &[D3d12TextureBarrier]) -> Self {
        Self {
            barrier_type: D3D12_BARRIER_TYPE_TEXTURE,
            num_barriers: barriers.len() as u32,
            barriers: D3d12BarrierGroupPtr {
                p_texture_barriers: barriers.as_ptr(),
            },
        }
    }

    #[must_use]
    pub fn buffer(barriers: &[D3d12BufferBarrier]) -> Self {
        Self {
            barrier_type: D3D12_BARRIER_TYPE_BUFFER,
            num_barriers: barriers.len() as u32,
            barriers: D3d12BarrierGroupPtr {
                p_buffer_barriers: barriers.as_ptr(),
            },
        }
    }
}

// ============================================================================
// 2. Vulkan 1.3/1.4 Synchronization2 FFI-Ready Definitions
// ============================================================================

pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: u32 = 1_000_314_000;
pub const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2: u32 = 1_000_314_001;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2: u32 = 1_000_314_002;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: u32 = 1_000_314_003;

pub const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
pub const VK_REMAINING_MIP_LEVELS: u32 = u32::MAX;
pub const VK_REMAINING_ARRAY_LAYERS: u32 = u32::MAX;
pub const VK_WHOLE_SIZE: u64 = u64::MAX;

pub const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x0000_0001;
pub const VK_IMAGE_ASPECT_DEPTH_BIT: u32 = 0x0000_0002;
pub const VK_IMAGE_ASPECT_STENCIL_BIT: u32 = 0x0000_0004;
pub const VK_IMAGE_ASPECT_METADATA_BIT: u32 = 0x0000_0008;
pub const VK_IMAGE_ASPECT_PLANE_0_BIT: u32 = 0x0000_0010;
pub const VK_IMAGE_ASPECT_PLANE_1_BIT: u32 = 0x0000_0020;
pub const VK_IMAGE_ASPECT_PLANE_2_BIT: u32 = 0x0000_0040;

define_bitflags!(
    VkPipelineStageFlags2,
    u64,
    "Vulkan 1.3/1.4 Synchronization2 pipeline stage mask (`VkPipelineStageFlags2`)."
);

impl VkPipelineStageFlags2 {
    pub const NONE: Self = Self(0);
    pub const TOP_OF_PIPE_BIT: Self = Self(0x0000_0001);
    pub const DRAW_INDIRECT_BIT: Self = Self(0x0000_0002);
    pub const VERTEX_INPUT_BIT: Self = Self(0x0000_0004);
    pub const VERTEX_SHADER_BIT: Self = Self(0x0000_0008);
    pub const TESSELLATION_CONTROL_SHADER_BIT: Self = Self(0x0000_0010);
    pub const TESSELLATION_EVALUATION_SHADER_BIT: Self = Self(0x0000_0020);
    pub const GEOMETRY_SHADER_BIT: Self = Self(0x0000_0040);
    pub const FRAGMENT_SHADER_BIT: Self = Self(0x0000_0080);
    pub const EARLY_FRAGMENT_TESTS_BIT: Self = Self(0x0000_0100);
    pub const LATE_FRAGMENT_TESTS_BIT: Self = Self(0x0000_0200);
    pub const COLOR_ATTACHMENT_OUTPUT_BIT: Self = Self(0x0000_0400);
    pub const COMPUTE_SHADER_BIT: Self = Self(0x0000_0800);
    pub const ALL_TRANSFER_BIT: Self = Self(0x0000_1000);
    pub const TRANSFER_BIT: Self = Self(0x0000_1000);
    pub const BOTTOM_OF_PIPE_BIT: Self = Self(0x0000_2000);
    pub const HOST_BIT: Self = Self(0x0000_4000);
    pub const ALL_GRAPHICS_BIT: Self = Self(0x0000_8000);
    pub const ALL_COMMANDS_BIT: Self = Self(0x0001_0000);
    pub const CONDITIONAL_RENDERING_BIT_EXT: Self = Self(0x0004_0000);
    pub const TASK_SHADER_BIT_EXT: Self = Self(0x0008_0000);
    pub const MESH_SHADER_BIT_EXT: Self = Self(0x0010_0000);
    pub const RAY_TRACING_SHADER_BIT_KHR: Self = Self(0x0020_0000);
    pub const FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR: Self = Self(0x0040_0000);
    pub const FRAGMENT_DENSITY_PROCESS_BIT_EXT: Self = Self(0x0080_0000);
    pub const TRANSFORM_FEEDBACK_BIT_EXT: Self = Self(0x0100_0000);
    pub const ACCELERATION_STRUCTURE_BUILD_BIT_KHR: Self = Self(0x0200_0000);
    pub const VIDEO_DECODE_BIT_KHR: Self = Self(0x0400_0000);
    pub const VIDEO_ENCODE_BIT_KHR: Self = Self(0x0800_0000);
    pub const ACCELERATION_STRUCTURE_COPY_BIT_KHR: Self = Self(0x1000_0000);
    pub const COPY_BIT: Self = Self(0x0001_0000_0000);
    pub const RESOLVE_BIT: Self = Self(0x0002_0000_0000);
    pub const BLIT_BIT: Self = Self(0x0004_0000_0000);
    pub const CLEAR_BIT: Self = Self(0x0008_0000_0000);
    pub const INDEX_INPUT_BIT: Self = Self(0x0010_0000_0000);
    pub const VERTEX_ATTRIBUTE_INPUT_BIT: Self = Self(0x0020_0000_0000);
    pub const PRE_RASTERIZATION_SHADERS_BIT: Self = Self(0x0040_0000_0000);
}

pub const VK_PIPELINE_STAGE_2_NONE: VkPipelineStageFlags2 = VkPipelineStageFlags2::NONE;
pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TOP_OF_PIPE_BIT;
pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::DRAW_INDIRECT_BIT;
pub const VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::VERTEX_INPUT_BIT;
pub const VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::VERTEX_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TESSELLATION_CONTROL_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TESSELLATION_EVALUATION_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::GEOMETRY_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT;
pub const VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT;
pub const VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT;
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
pub const VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::ALL_TRANSFER_BIT;
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TRANSFER_BIT;
pub const VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::BOTTOM_OF_PIPE_BIT;
pub const VK_PIPELINE_STAGE_2_HOST_BIT: VkPipelineStageFlags2 = VkPipelineStageFlags2::HOST_BIT;
pub const VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::ALL_GRAPHICS_BIT;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::ALL_COMMANDS_BIT;
pub const VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT;
pub const VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TASK_SHADER_BIT_EXT;
pub const VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::MESH_SHADER_BIT_EXT;
pub const VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::TRANSFORM_FEEDBACK_BIT_EXT;
pub const VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::VIDEO_DECODE_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::VIDEO_ENCODE_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_BIT_KHR;
pub const VK_PIPELINE_STAGE_2_COPY_BIT: VkPipelineStageFlags2 = VkPipelineStageFlags2::COPY_BIT;
pub const VK_PIPELINE_STAGE_2_RESOLVE_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::RESOLVE_BIT;
pub const VK_PIPELINE_STAGE_2_BLIT_BIT: VkPipelineStageFlags2 = VkPipelineStageFlags2::BLIT_BIT;
pub const VK_PIPELINE_STAGE_2_CLEAR_BIT: VkPipelineStageFlags2 = VkPipelineStageFlags2::CLEAR_BIT;
pub const VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::INDEX_INPUT_BIT;
pub const VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT;
pub const VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT: VkPipelineStageFlags2 =
    VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT;

define_bitflags!(
    VkAccessFlags2,
    u64,
    "Vulkan 1.3/1.4 Synchronization2 memory access mask (`VkAccessFlags2`)."
);

impl VkAccessFlags2 {
    pub const NONE: Self = Self(0);
    pub const INDIRECT_COMMAND_READ_BIT: Self = Self(0x0000_0001);
    pub const INDEX_READ_BIT: Self = Self(0x0000_0002);
    pub const VERTEX_ATTRIBUTE_READ_BIT: Self = Self(0x0000_0004);
    pub const UNIFORM_READ_BIT: Self = Self(0x0000_0008);
    pub const INPUT_ATTACHMENT_READ_BIT: Self = Self(0x0000_0010);
    pub const SHADER_READ_BIT: Self = Self(0x0000_0020);
    pub const SHADER_WRITE_BIT: Self = Self(0x0000_0040);
    pub const COLOR_ATTACHMENT_READ_BIT: Self = Self(0x0000_0080);
    pub const COLOR_ATTACHMENT_WRITE_BIT: Self = Self(0x0000_0100);
    pub const DEPTH_STENCIL_ATTACHMENT_READ_BIT: Self = Self(0x0000_0200);
    pub const DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: Self = Self(0x0000_0400);
    pub const TRANSFER_READ_BIT: Self = Self(0x0000_0800);
    pub const TRANSFER_WRITE_BIT: Self = Self(0x0000_1000);
    pub const HOST_READ_BIT: Self = Self(0x0000_2000);
    pub const HOST_WRITE_BIT: Self = Self(0x0000_4000);
    pub const MEMORY_READ_BIT: Self = Self(0x0000_8000);
    pub const MEMORY_WRITE_BIT: Self = Self(0x0001_0000);
    pub const COMMAND_PREPROCESS_READ_BIT_EXT: Self = Self(0x0002_0000);
    pub const COMMAND_PREPROCESS_WRITE_BIT_EXT: Self = Self(0x0004_0000);
    pub const COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT: Self = Self(0x0008_0000);
    pub const CONDITIONAL_RENDERING_READ_BIT_EXT: Self = Self(0x0010_0000);
    pub const ACCELERATION_STRUCTURE_READ_BIT_KHR: Self = Self(0x0020_0000);
    pub const ACCELERATION_STRUCTURE_WRITE_BIT_KHR: Self = Self(0x0040_0000);
    pub const FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR: Self = Self(0x0080_0000);
    pub const FRAGMENT_DENSITY_MAP_READ_BIT_EXT: Self = Self(0x0100_0000);
    pub const TRANSFORM_FEEDBACK_WRITE_BIT_EXT: Self = Self(0x0200_0000);
    pub const TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT: Self = Self(0x0400_0000);
    pub const TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT: Self = Self(0x0800_0000);
    pub const SHADER_SAMPLED_READ_BIT: Self = Self(0x0001_0000_0000);
    pub const SHADER_STORAGE_READ_BIT: Self = Self(0x0002_0000_0000);
    pub const SHADER_STORAGE_WRITE_BIT: Self = Self(0x0004_0000_0000);
    pub const VIDEO_DECODE_READ_BIT_KHR: Self = Self(0x0008_0000_0000);
    pub const VIDEO_DECODE_WRITE_BIT_KHR: Self = Self(0x0010_0000_0000);
    pub const VIDEO_ENCODE_READ_BIT_KHR: Self = Self(0x0020_0000_0000);
    pub const VIDEO_ENCODE_WRITE_BIT_KHR: Self = Self(0x0040_0000_0000);
    pub const SHADER_BINDING_TABLE_READ_BIT_KHR: Self = Self(0x0100_0000_0000);

    const ALL_WRITE_BITS: u64 = Self::SHADER_WRITE_BIT.0
        | Self::COLOR_ATTACHMENT_WRITE_BIT.0
        | Self::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0
        | Self::TRANSFER_WRITE_BIT.0
        | Self::HOST_WRITE_BIT.0
        | Self::MEMORY_WRITE_BIT.0
        | Self::COMMAND_PREPROCESS_WRITE_BIT_EXT.0
        | Self::ACCELERATION_STRUCTURE_WRITE_BIT_KHR.0
        | Self::TRANSFORM_FEEDBACK_WRITE_BIT_EXT.0
        | Self::TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT.0
        | Self::SHADER_STORAGE_WRITE_BIT.0
        | Self::VIDEO_DECODE_WRITE_BIT_KHR.0
        | Self::VIDEO_ENCODE_WRITE_BIT_KHR.0
        | 0x0800_0000_0000 // VK_ACCESS_2_OPTICAL_FLOW_WRITE_BIT_NV
        | 0x2000_0000_0000 // VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT
        | 0x0001_0000_0000_0000 // VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM
        | 0x0010_0000_0000_0000 // VK_ACCESS_2_SHADER_TILE_ATTACHMENT_WRITE_BIT_QCOM
        | 0x0100_0000_0000_0000; // VK_ACCESS_2_MEMORY_DECOMPRESSION_WRITE_BIT_EXT

    /// Returns `true` if any write access flag is set.
    #[inline]
    #[must_use]
    pub const fn has_write(self) -> bool {
        (self.0 & Self::ALL_WRITE_BITS) != 0
    }
}

pub const VK_ACCESS_2_NONE: VkAccessFlags2 = VkAccessFlags2::NONE;
pub const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::INDIRECT_COMMAND_READ_BIT;
pub const VK_ACCESS_2_INDEX_READ_BIT: VkAccessFlags2 = VkAccessFlags2::INDEX_READ_BIT;
pub const VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT;
pub const VK_ACCESS_2_UNIFORM_READ_BIT: VkAccessFlags2 = VkAccessFlags2::UNIFORM_READ_BIT;
pub const VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::INPUT_ATTACHMENT_READ_BIT;
pub const VK_ACCESS_2_SHADER_READ_BIT: VkAccessFlags2 = VkAccessFlags2::SHADER_READ_BIT;
pub const VK_ACCESS_2_SHADER_WRITE_BIT: VkAccessFlags2 = VkAccessFlags2::SHADER_WRITE_BIT;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT: VkAccessFlags2 =
    VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: VkAccessFlags2 =
    VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: VkAccessFlags2 = VkAccessFlags2::TRANSFER_READ_BIT;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: VkAccessFlags2 = VkAccessFlags2::TRANSFER_WRITE_BIT;
pub const VK_ACCESS_2_HOST_READ_BIT: VkAccessFlags2 = VkAccessFlags2::HOST_READ_BIT;
pub const VK_ACCESS_2_HOST_WRITE_BIT: VkAccessFlags2 = VkAccessFlags2::HOST_WRITE_BIT;
pub const VK_ACCESS_2_MEMORY_READ_BIT: VkAccessFlags2 = VkAccessFlags2::MEMORY_READ_BIT;
pub const VK_ACCESS_2_MEMORY_WRITE_BIT: VkAccessFlags2 = VkAccessFlags2::MEMORY_WRITE_BIT;
pub const VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT: VkAccessFlags2 =
    VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT;
pub const VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR;
pub const VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
pub const VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR;
pub const VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT: VkAccessFlags2 =
    VkAccessFlags2::TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
pub const VK_ACCESS_2_SHADER_SAMPLED_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::SHADER_SAMPLED_READ_BIT;
pub const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: VkAccessFlags2 =
    VkAccessFlags2::SHADER_STORAGE_READ_BIT;
pub const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: VkAccessFlags2 =
    VkAccessFlags2::SHADER_STORAGE_WRITE_BIT;
pub const VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::VIDEO_DECODE_READ_BIT_KHR;
pub const VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::VIDEO_DECODE_WRITE_BIT_KHR;
pub const VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::VIDEO_ENCODE_READ_BIT_KHR;
pub const VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::VIDEO_ENCODE_WRITE_BIT_KHR;
pub const VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR: VkAccessFlags2 =
    VkAccessFlags2::SHADER_BINDING_TABLE_READ_BIT_KHR;

/// Vulkan image layout (`VkImageLayout`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct VkImageLayout(pub u32);

impl VkImageLayout {
    pub const UNDEFINED: Self = Self(0);
    pub const GENERAL: Self = Self(1);
    pub const COLOR_ATTACHMENT_OPTIMAL: Self = Self(2);
    pub const DEPTH_STENCIL_ATTACHMENT_OPTIMAL: Self = Self(3);
    pub const DEPTH_STENCIL_READ_ONLY_OPTIMAL: Self = Self(4);
    pub const SHADER_READ_ONLY_OPTIMAL: Self = Self(5);
    pub const TRANSFER_SRC_OPTIMAL: Self = Self(6);
    pub const TRANSFER_DST_OPTIMAL: Self = Self(7);
    pub const PREINITIALIZED: Self = Self(8);
    pub const DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL: Self = Self(1_000_117_000);
    pub const DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL: Self = Self(1_000_117_001);
    pub const DEPTH_ATTACHMENT_OPTIMAL: Self = Self(1_000_241_000);
    pub const DEPTH_READ_ONLY_OPTIMAL: Self = Self(1_000_241_001);
    pub const STENCIL_ATTACHMENT_OPTIMAL: Self = Self(1_000_241_002);
    pub const STENCIL_READ_ONLY_OPTIMAL: Self = Self(1_000_241_003);
    pub const READ_ONLY_OPTIMAL: Self = Self(1_000_314_000);
    pub const ATTACHMENT_OPTIMAL: Self = Self(1_000_314_001);
    pub const PRESENT_SRC_KHR: Self = Self(1_000_001_002);
    pub const VIDEO_DECODE_DST_KHR: Self = Self(1_000_024_000);
    pub const VIDEO_DECODE_SRC_KHR: Self = Self(1_000_024_001);
    pub const VIDEO_DECODE_DPB_KHR: Self = Self(1_000_024_002);
    pub const FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR: Self = Self(1_000_164_003);
    pub const VIDEO_ENCODE_DST_KHR: Self = Self(1_000_299_000);
    pub const VIDEO_ENCODE_SRC_KHR: Self = Self(1_000_299_001);
    pub const VIDEO_ENCODE_DPB_KHR: Self = Self(1_000_299_002);
}

pub const VK_IMAGE_LAYOUT_UNDEFINED: VkImageLayout = VkImageLayout::UNDEFINED;
pub const VK_IMAGE_LAYOUT_GENERAL: VkImageLayout = VkImageLayout::GENERAL;
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: VkImageLayout =
    VkImageLayout::COLOR_ATTACHMENT_OPTIMAL;
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: VkImageLayout =
    VkImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: VkImageLayout =
    VkImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: VkImageLayout =
    VkImageLayout::SHADER_READ_ONLY_OPTIMAL;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: VkImageLayout = VkImageLayout::TRANSFER_SRC_OPTIMAL;
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: VkImageLayout = VkImageLayout::TRANSFER_DST_OPTIMAL;
pub const VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL: VkImageLayout = VkImageLayout::READ_ONLY_OPTIMAL;
pub const VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL: VkImageLayout = VkImageLayout::ATTACHMENT_OPTIMAL;
pub const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: VkImageLayout = VkImageLayout::PRESENT_SRC_KHR;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR: VkImageLayout = VkImageLayout::VIDEO_DECODE_DST_KHR;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR: VkImageLayout = VkImageLayout::VIDEO_DECODE_SRC_KHR;
pub const VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR: VkImageLayout =
    VkImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DST_KHR: VkImageLayout = VkImageLayout::VIDEO_ENCODE_DST_KHR;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR: VkImageLayout = VkImageLayout::VIDEO_ENCODE_SRC_KHR;

/// Subresource range (`VkImageSubresourceRange`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkImageSubresourceRange {
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

impl Default for VkImageSubresourceRange {
    fn default() -> Self {
        Self {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: VK_REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: VK_REMAINING_ARRAY_LAYERS,
        }
    }
}

impl From<VkImageSubresourceRange> for crate::vulkan::VkImageSubresourceRange {
    #[inline]
    fn from(r: VkImageSubresourceRange) -> Self {
        Self {
            aspect_mask: r.aspect_mask,
            base_mip_level: r.base_mip_level,
            level_count: r.level_count,
            base_array_layer: r.base_array_layer,
            layer_count: r.layer_count,
        }
    }
}

impl From<crate::vulkan::VkImageSubresourceRange> for VkImageSubresourceRange {
    #[inline]
    fn from(r: crate::vulkan::VkImageSubresourceRange) -> Self {
        Self {
            aspect_mask: r.aspect_mask,
            base_mip_level: r.base_mip_level,
            level_count: r.level_count,
            base_array_layer: r.base_array_layer,
            layer_count: r.layer_count,
        }
    }
}

/// Global memory barrier (`VkMemoryBarrier2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_stage_mask: VkPipelineStageFlags2,
    pub src_access_mask: VkAccessFlags2,
    pub dst_stage_mask: VkPipelineStageFlags2,
    pub dst_access_mask: VkAccessFlags2,
}

impl Default for VkMemoryBarrier2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::NONE,
            src_access_mask: VkAccessFlags2::NONE,
            dst_stage_mask: VkPipelineStageFlags2::NONE,
            dst_access_mask: VkAccessFlags2::NONE,
        }
    }
}

/// Buffer memory barrier (`VkBufferMemoryBarrier2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkBufferMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_stage_mask: VkPipelineStageFlags2,
    pub src_access_mask: VkAccessFlags2,
    pub dst_stage_mask: VkPipelineStageFlags2,
    pub dst_access_mask: VkAccessFlags2,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub buffer: u64,
    pub offset: u64,
    pub size: u64,
}

impl Default for VkBufferMemoryBarrier2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::NONE,
            src_access_mask: VkAccessFlags2::NONE,
            dst_stage_mask: VkPipelineStageFlags2::NONE,
            dst_access_mask: VkAccessFlags2::NONE,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer: 0,
            offset: 0,
            size: VK_WHOLE_SIZE,
        }
    }
}

impl From<VkBufferMemoryBarrier2> for crate::render_graph::VkBufferMemoryBarrier2 {
    #[inline]
    fn from(b: VkBufferMemoryBarrier2) -> Self {
        Self {
            s_type: b.s_type,
            p_next: b.p_next,
            src_stage_mask: b.src_stage_mask.0,
            src_access_mask: b.src_access_mask.0,
            dst_stage_mask: b.dst_stage_mask.0,
            dst_access_mask: b.dst_access_mask.0,
            src_queue_family_index: b.src_queue_family_index,
            dst_queue_family_index: b.dst_queue_family_index,
            buffer: b.buffer,
            offset: b.offset,
            size: b.size,
        }
    }
}

/// Image memory barrier (`VkImageMemoryBarrier2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkImageMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_stage_mask: VkPipelineStageFlags2,
    pub src_access_mask: VkAccessFlags2,
    pub dst_stage_mask: VkPipelineStageFlags2,
    pub dst_access_mask: VkAccessFlags2,
    pub old_layout: VkImageLayout,
    pub new_layout: VkImageLayout,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: u64,
    pub subresource_range: VkImageSubresourceRange,
}

impl Default for VkImageMemoryBarrier2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::NONE,
            src_access_mask: VkAccessFlags2::NONE,
            dst_stage_mask: VkPipelineStageFlags2::NONE,
            dst_access_mask: VkAccessFlags2::NONE,
            old_layout: VkImageLayout::UNDEFINED,
            new_layout: VkImageLayout::GENERAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: 0,
            subresource_range: VkImageSubresourceRange::default(),
        }
    }
}

impl From<VkImageMemoryBarrier2> for crate::render_graph::VkImageMemoryBarrier2 {
    #[inline]
    fn from(b: VkImageMemoryBarrier2) -> Self {
        Self {
            s_type: b.s_type,
            p_next: b.p_next,
            src_stage_mask: b.src_stage_mask.0,
            src_access_mask: b.src_access_mask.0,
            dst_stage_mask: b.dst_stage_mask.0,
            dst_access_mask: b.dst_access_mask.0,
            old_layout: b.old_layout.0,
            new_layout: b.new_layout.0,
            src_queue_family_index: b.src_queue_family_index,
            dst_queue_family_index: b.dst_queue_family_index,
            image: b.image,
            subresource_range: b.subresource_range.into(),
        }
    }
}

/// Top-level Synchronization2 dependency descriptor (`VkDependencyInfo`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkDependencyInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dependency_flags: u32,
    pub memory_barrier_count: u32,
    pub p_memory_barriers: *const VkMemoryBarrier2,
    pub buffer_memory_barrier_count: u32,
    pub p_buffer_memory_barriers: *const VkBufferMemoryBarrier2,
    pub image_memory_barrier_count: u32,
    pub p_image_memory_barriers: *const VkImageMemoryBarrier2,
}

impl Default for VkDependencyInfo {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<D3d12GlobalBarrier>() == 16);
    assert!(size_of::<D3d12BarrierSubresourceRange>() == 24);
    assert!(size_of::<D3d12TextureBarrier>() == 64);
    assert!(offset_of!(D3d12TextureBarrier, p_resource) == 24);
    assert!(offset_of!(D3d12TextureBarrier, subresources) == 32);
    assert!(offset_of!(D3d12TextureBarrier, flags) == 56);
    assert!(size_of::<D3d12BufferBarrier>() == 40);
    assert!(offset_of!(D3d12BufferBarrier, p_resource) == 16);
    assert!(offset_of!(D3d12BufferBarrier, offset) == 24);
    assert!(offset_of!(D3d12BufferBarrier, size) == 32);
    assert!(size_of::<D3d12BarrierGroup>() == 16);

    assert!(size_of::<VkMemoryBarrier2>() == 48);
    assert!(offset_of!(VkMemoryBarrier2, src_stage_mask) == 16);
    assert!(size_of::<VkBufferMemoryBarrier2>() == 80);
    assert!(offset_of!(VkBufferMemoryBarrier2, buffer) == 56);
    assert!(size_of::<VkImageMemoryBarrier2>() == 96);
    assert!(offset_of!(VkImageMemoryBarrier2, image) == 64);
    assert!(offset_of!(VkImageMemoryBarrier2, subresource_range) == 72);
    assert!(size_of::<VkDependencyInfo>() == 64);
};

// ============================================================================
// 3. Translator Configuration, Diagnostics & Pure-Rust Inputs
// ============================================================================

/// Queue family scope for queue-aware stage clamping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BarrierQueueKind {
    #[default]
    Direct,
    Compute,
    Copy,
}

/// Optional Vulkan Synchronization2 device extension flags controlling optional stage/access bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sync2DeviceCaps {
    pub ray_tracing: bool,
    pub transform_feedback: bool,
    pub fragment_shading_rate: bool,
    pub conditional_rendering: bool,
    pub video_decode: bool,
    pub video_encode: bool,
}

impl Default for Sync2DeviceCaps {
    fn default() -> Self {
        Self {
            ray_tracing: true,
            transform_feedback: true,
            fragment_shading_rate: true,
            conditional_rendering: true,
            video_decode: true,
            video_encode: true,
        }
    }
}

impl Sync2DeviceCaps {
    /// Strict Vulkan 1.3 core capabilities with optional extension stages disabled.
    #[must_use]
    pub const fn core_1_3() -> Self {
        Self {
            ray_tracing: false,
            transform_feedback: false,
            fragment_shading_rate: false,
            conditional_rendering: false,
            video_decode: false,
            video_encode: false,
        }
    }
}

/// Metadata describing a texture resource for subresource and layout translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureBarrierResourceInfo {
    pub vk_image: u64,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub aspect_mask: u32,
    pub is_swapchain: bool,
    pub tracked_layout: Option<VkImageLayout>,
}

impl Default for TextureBarrierResourceInfo {
    fn default() -> Self {
        Self {
            vk_image: 0,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: None,
        }
    }
}

/// Metadata describing a buffer resource for barrier translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BufferBarrierResourceInfo {
    pub vk_buffer: u64,
}

/// Pure-Rust representation of a D3D12 Enhanced Barrier operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnhancedBarrierDesc {
    Global(D3d12GlobalBarrier),
    Texture {
        sync_before: D3d12BarrierSync,
        sync_after: D3d12BarrierSync,
        access_before: D3d12BarrierAccess,
        access_after: D3d12BarrierAccess,
        layout_before: D3d12BarrierLayout,
        layout_after: D3d12BarrierLayout,
        resource: TextureBarrierResourceInfo,
        subresources: D3d12BarrierSubresourceRange,
        flags: D3d12TextureBarrierFlags,
    },
    Buffer {
        sync_before: D3d12BarrierSync,
        sync_after: D3d12BarrierSync,
        access_before: D3d12BarrierAccess,
        access_after: D3d12BarrierAccess,
        resource: BufferBarrierResourceInfo,
        offset: u64,
        size: u64,
    },
}

/// Translated Vulkan Synchronization2 barrier item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslatedBarrier {
    Memory(VkMemoryBarrier2),
    Buffer(VkBufferMemoryBarrier2),
    Image(VkImageMemoryBarrier2),
}

/// Accumulated Vulkan Synchronization2 barriers ready for `vkCmdPipelineBarrier2`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TranslatedBarrierBatch {
    pub memory_barriers: Vec<VkMemoryBarrier2>,
    pub buffer_barriers: Vec<VkBufferMemoryBarrier2>,
    pub image_barriers: Vec<VkImageMemoryBarrier2>,
    pub diagnostics: TranslationDiagnostics,
}

impl TranslatedBarrierBatch {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.memory_barriers.is_empty()
            && self.buffer_barriers.is_empty()
            && self.image_barriers.is_empty()
    }

    #[must_use]
    pub fn total_barriers(&self) -> usize {
        self.memory_barriers.len() + self.buffer_barriers.len() + self.image_barriers.len()
    }

    /// Clears all queued barriers while keeping allocated vector capacity for reuse.
    pub fn clear(&mut self) {
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
        self.diagnostics = TranslationDiagnostics::default();
    }

    /// Borrows the barrier vectors into a zero-copy `VkDependencyInfo`.
    #[must_use]
    pub fn as_vk_dependency_info(&self) -> VkDependencyInfo {
        VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: self.memory_barriers.len() as u32,
            p_memory_barriers: if self.memory_barriers.is_empty() {
                ptr::null()
            } else {
                self.memory_barriers.as_ptr()
            },
            buffer_memory_barrier_count: self.buffer_barriers.len() as u32,
            p_buffer_memory_barriers: if self.buffer_barriers.is_empty() {
                ptr::null()
            } else {
                self.buffer_barriers.as_ptr()
            },
            image_memory_barrier_count: self.image_barriers.len() as u32,
            p_image_memory_barriers: if self.image_barriers.is_empty() {
                ptr::null()
            } else {
                self.image_barriers.as_ptr()
            },
        }
    }

    pub fn push(&mut self, barrier: TranslatedBarrier) {
        match barrier {
            TranslatedBarrier::Memory(mb) => self.memory_barriers.push(mb),
            TranslatedBarrier::Buffer(bb) => self.buffer_barriers.push(bb),
            TranslatedBarrier::Image(ib) => self.image_barriers.push(ib),
        }
    }

    /// Coalesces barriers within this batch: drops redundant no-ops, merges all global memory
    /// barriers into at most one `VkMemoryBarrier2`, and merges duplicate resource barriers.
    pub fn coalesce(&mut self) -> CoalesceStats {
        let mut stats = CoalesceStats {
            input_count: self.total_barriers(),
            ..Default::default()
        };

        let mut merged_mem: Option<VkMemoryBarrier2> = None;
        for &mb in &self.memory_barriers {
            if is_noop_memory_barrier(&mb) {
                if mb.src_stage_mask.is_empty() || mb.dst_stage_mask.is_empty() {
                    stats.dropped_empty_stage += 1;
                } else {
                    stats.dropped_noop_read_to_read += 1;
                }
                continue;
            }
            if let Some(prev) = &mut merged_mem {
                prev.src_stage_mask |= mb.src_stage_mask;
                prev.src_access_mask |= mb.src_access_mask;
                prev.dst_stage_mask |= mb.dst_stage_mask;
                prev.dst_access_mask |= mb.dst_access_mask;
                stats.merged_global_barriers += 1;
            } else {
                merged_mem = Some(mb);
            }
        }
        self.memory_barriers.clear();
        if let Some(mb) = merged_mem {
            self.memory_barriers.push(mb);
        }

        let mut next_bufs: Vec<VkBufferMemoryBarrier2> =
            Vec::with_capacity(self.buffer_barriers.len());
        for &bb in &self.buffer_barriers {
            if is_noop_buffer_barrier(&bb) {
                if bb.src_stage_mask.is_empty() || bb.dst_stage_mask.is_empty() {
                    stats.dropped_empty_stage += 1;
                } else {
                    stats.dropped_noop_read_to_read += 1;
                }
                continue;
            }
            if let Some(prev) = next_bufs
                .iter_mut()
                .rev()
                .find(|p| same_buffer_target(p, &bb))
            {
                prev.src_stage_mask |= bb.src_stage_mask;
                prev.src_access_mask |= bb.src_access_mask;
                prev.dst_stage_mask |= bb.dst_stage_mask;
                prev.dst_access_mask |= bb.dst_access_mask;
                stats.merged_resource_barriers += 1;
            } else {
                next_bufs.push(bb);
            }
        }
        self.buffer_barriers = next_bufs;

        let mut next_imgs: Vec<VkImageMemoryBarrier2> =
            Vec::with_capacity(self.image_barriers.len());
        for &ib in &self.image_barriers {
            if is_noop_image_barrier(&ib) {
                if ib.src_stage_mask.is_empty() || ib.dst_stage_mask.is_empty() {
                    stats.dropped_empty_stage += 1;
                } else {
                    stats.dropped_noop_read_to_read += 1;
                }
                continue;
            }
            if let Some(prev) = next_imgs
                .iter_mut()
                .rev()
                .find(|p| same_image_transition(p, &ib))
            {
                prev.src_stage_mask |= ib.src_stage_mask;
                prev.src_access_mask |= ib.src_access_mask;
                prev.dst_stage_mask |= ib.dst_stage_mask;
                prev.dst_access_mask |= ib.dst_access_mask;
                stats.merged_resource_barriers += 1;
            } else {
                next_imgs.push(ib);
            }
        }
        self.image_barriers = next_imgs;

        stats.output_count = self.total_barriers();
        stats
    }
}

/// Sanitization and split-barrier statistics recorded during translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranslationDiagnostics {
    pub stripped_incompatible_access_bits: u64,
    pub sanitized_undefined_new_layout: u32,
    pub sanitized_no_access_conflicts: u32,
    pub paired_split_barriers: u32,
    pub unpaired_split_flushes: u32,
    pub split_conflicts_flushed: u32,
}

/// Classification of a barrier's split-barrier role (`D3D12_BARRIER_SYNC_SPLIT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitBarrierRole {
    Normal,
    Begin,
    End,
    Both,
}

impl SplitBarrierRole {
    #[inline]
    #[must_use]
    pub const fn classify(sync_before: D3d12BarrierSync, sync_after: D3d12BarrierSync) -> Self {
        match (
            sync_before.contains(D3d12BarrierSync::SPLIT),
            sync_after.contains(D3d12BarrierSync::SPLIT),
        ) {
            (false, false) => Self::Normal,
            (false, true) => Self::Begin,
            (true, false) => Self::End,
            (true, true) => Self::Both,
        }
    }
}

// ============================================================================
// 4. Spec-Accurate Sync, Access, Layout, and Subresource Translation
// ============================================================================

/// Translates `D3D12_BARRIER_SYNC` flags into Vulkan `VkPipelineStageFlags2`.
///
/// `D3D12_BARRIER_SYNC_SPLIT` is stripped (it does not correspond to a Vulkan pipeline stage).
#[must_use]
pub const fn translate_barrier_sync(sync: D3d12BarrierSync) -> VkPipelineStageFlags2 {
    translate_barrier_sync_with_caps(
        sync,
        D3d12BarrierAccess::COMMON,
        BarrierQueueKind::Direct,
        &Sync2DeviceCaps {
            ray_tracing: true,
            transform_feedback: true,
            fragment_shading_rate: true,
            conditional_rendering: true,
            video_decode: true,
            video_encode: true,
        },
    )
}

/// Translates `D3D12_BARRIER_SYNC` flags with access hints, queue family clamping, and device caps.
#[must_use]
pub const fn translate_barrier_sync_with_caps(
    sync: D3d12BarrierSync,
    access_hint: D3d12BarrierAccess,
    queue_kind: BarrierQueueKind,
    caps: &Sync2DeviceCaps,
) -> VkPipelineStageFlags2 {
    let raw = sync.0 & !D3d12BarrierSync::SPLIT.0;
    if raw == 0 {
        return VkPipelineStageFlags2::NONE;
    }

    let mut stages: u64 = 0;

    if (raw & D3d12BarrierSync::ALL.0) != 0 {
        stages |= VkPipelineStageFlags2::ALL_COMMANDS_BIT.0;
        return clamp_stages_for_queue(VkPipelineStageFlags2(stages), queue_kind);
    }

    if (raw & D3d12BarrierSync::DRAW.0) != 0 {
        stages |= VkPipelineStageFlags2::ALL_GRAPHICS_BIT.0;
    }
    if (raw & D3d12BarrierSync::INDEX_INPUT.0) != 0 {
        stages |= VkPipelineStageFlags2::INDEX_INPUT_BIT.0;
    }
    if (raw & D3d12BarrierSync::VERTEX_SHADING.0) != 0 {
        stages |= VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT.0
            | VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT.0;
        if caps.transform_feedback
            && access_hint.contains(D3d12BarrierAccess::STREAM_OUTPUT)
            && !access_hint.contains(D3d12BarrierAccess::NO_ACCESS)
        {
            stages |= VkPipelineStageFlags2::TRANSFORM_FEEDBACK_BIT_EXT.0;
        }
    }
    if (raw & D3d12BarrierSync::PIXEL_SHADING.0) != 0 {
        stages |= VkPipelineStageFlags2::FRAGMENT_SHADER_BIT.0;
        if caps.fragment_shading_rate
            && access_hint.contains(D3d12BarrierAccess::SHADING_RATE_SOURCE)
            && !access_hint.contains(D3d12BarrierAccess::NO_ACCESS)
        {
            stages |= VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR.0;
        }
    }
    if (raw & D3d12BarrierSync::DEPTH_STENCIL.0) != 0 {
        stages |= VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT.0
            | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT.0;
    }
    if (raw & D3d12BarrierSync::RENDER_TARGET.0) != 0 {
        stages |= VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0;
    }
    if (raw & D3d12BarrierSync::COMPUTE_SHADING.0) != 0 {
        stages |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
    }
    if (raw & D3d12BarrierSync::RAYTRACING.0) != 0 {
        stages |= if caps.ray_tracing {
            VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR.0
        } else {
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0
        };
    }
    if (raw & D3d12BarrierSync::COPY.0) != 0 {
        stages |= VkPipelineStageFlags2::COPY_BIT.0;
    }
    if (raw & D3d12BarrierSync::RESOLVE.0) != 0 {
        stages |= VkPipelineStageFlags2::RESOLVE_BIT.0;
    }
    // EXECUTE_INDIRECT and PREDICATION share bit 0x800 in d3d12.h.
    if (raw & D3d12BarrierSync::EXECUTE_INDIRECT.0) != 0 {
        stages |= VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0;
        if caps.conditional_rendering {
            stages |= VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0;
        }
    }
    if (raw & D3d12BarrierSync::ALL_SHADING.0) != 0 {
        stages |= VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT.0
            | VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT.0
            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT.0
            | VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
        if caps.transform_feedback
            && access_hint.contains(D3d12BarrierAccess::STREAM_OUTPUT)
            && !access_hint.contains(D3d12BarrierAccess::NO_ACCESS)
        {
            stages |= VkPipelineStageFlags2::TRANSFORM_FEEDBACK_BIT_EXT.0;
        }
        if caps.fragment_shading_rate
            && access_hint.contains(D3d12BarrierAccess::SHADING_RATE_SOURCE)
            && !access_hint.contains(D3d12BarrierAccess::NO_ACCESS)
        {
            stages |= VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR.0;
        }
    }
    if (raw & D3d12BarrierSync::NON_PIXEL_SHADING.0) != 0 {
        stages |= VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT.0
            | VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT.0
            | VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
        if caps.transform_feedback
            && access_hint.contains(D3d12BarrierAccess::STREAM_OUTPUT)
            && !access_hint.contains(D3d12BarrierAccess::NO_ACCESS)
        {
            stages |= VkPipelineStageFlags2::TRANSFORM_FEEDBACK_BIT_EXT.0;
        }
    }
    if (raw & D3d12BarrierSync::EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0) != 0 {
        if caps.ray_tracing {
            stages |= VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR.0;
        }
        stages |= VkPipelineStageFlags2::COPY_BIT.0;
    }
    if (raw & D3d12BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0) != 0 {
        stages |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0 | VkPipelineStageFlags2::CLEAR_BIT.0;
    }
    if (raw & D3d12BarrierSync::VIDEO_DECODE.0) != 0 {
        stages |= if caps.video_decode {
            VkPipelineStageFlags2::VIDEO_DECODE_BIT_KHR.0
        } else {
            VkPipelineStageFlags2::ALL_COMMANDS_BIT.0
        };
    }
    if (raw & D3d12BarrierSync::VIDEO_PROCESS.0) != 0 {
        stages |= VkPipelineStageFlags2::ALL_COMMANDS_BIT.0;
    }
    if (raw & D3d12BarrierSync::VIDEO_ENCODE.0) != 0 {
        stages |= if caps.video_encode {
            VkPipelineStageFlags2::VIDEO_ENCODE_BIT_KHR.0
        } else {
            VkPipelineStageFlags2::ALL_COMMANDS_BIT.0
        };
    }
    if (raw & D3d12BarrierSync::BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0) != 0 {
        stages |= if caps.ray_tracing {
            VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR.0
        } else {
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0
        };
    }
    if (raw & D3d12BarrierSync::COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) != 0 {
        stages |= if caps.ray_tracing {
            VkPipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_BIT_KHR.0
        } else {
            VkPipelineStageFlags2::COPY_BIT.0
        };
    }
    if (raw & D3d12BarrierSync::CONVERT_LINEAR_ALGEBRA_MATRIX.0) != 0 {
        stages |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
    }

    if stages == 0 {
        // Unknown future D3D12 sync bits fall back safely to ALL_COMMANDS.
        stages = VkPipelineStageFlags2::ALL_COMMANDS_BIT.0;
    }

    clamp_stages_for_queue(VkPipelineStageFlags2(stages), queue_kind)
}

#[must_use]
const fn clamp_stages_for_queue(
    stages: VkPipelineStageFlags2,
    queue_kind: BarrierQueueKind,
) -> VkPipelineStageFlags2 {
    if stages.0 == 0 {
        return stages;
    }
    match queue_kind {
        BarrierQueueKind::Direct => stages,
        BarrierQueueKind::Compute => {
            const COMPUTE_ALLOWED: u64 = VkPipelineStageFlags2::TOP_OF_PIPE_BIT.0
                | VkPipelineStageFlags2::BOTTOM_OF_PIPE_BIT.0
                | VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0
                | VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0
                | VkPipelineStageFlags2::ALL_TRANSFER_BIT.0
                | VkPipelineStageFlags2::COPY_BIT.0
                | VkPipelineStageFlags2::RESOLVE_BIT.0
                | VkPipelineStageFlags2::BLIT_BIT.0
                | VkPipelineStageFlags2::CLEAR_BIT.0
                | VkPipelineStageFlags2::HOST_BIT.0
                | VkPipelineStageFlags2::ALL_COMMANDS_BIT.0
                | VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR.0
                | VkPipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_BIT_KHR.0;
            let clamped = stages.0 & COMPUTE_ALLOWED;
            if clamped == 0 {
                VkPipelineStageFlags2::COMPUTE_SHADER_BIT
            } else {
                VkPipelineStageFlags2(clamped)
            }
        }
        BarrierQueueKind::Copy => {
            const COPY_ALLOWED: u64 = VkPipelineStageFlags2::TOP_OF_PIPE_BIT.0
                | VkPipelineStageFlags2::BOTTOM_OF_PIPE_BIT.0
                | VkPipelineStageFlags2::ALL_TRANSFER_BIT.0
                | VkPipelineStageFlags2::COPY_BIT.0
                | VkPipelineStageFlags2::RESOLVE_BIT.0
                | VkPipelineStageFlags2::BLIT_BIT.0
                | VkPipelineStageFlags2::CLEAR_BIT.0
                | VkPipelineStageFlags2::HOST_BIT.0
                | VkPipelineStageFlags2::ALL_COMMANDS_BIT.0
                | VkPipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_BIT_KHR.0;
            let clamped = stages.0 & COPY_ALLOWED;
            if clamped == 0 {
                VkPipelineStageFlags2::COPY_BIT
            } else {
                VkPipelineStageFlags2(clamped)
            }
        }
    }
}

/// Translates `D3D12_BARRIER_LAYOUT` to Vulkan `VkImageLayout` (non-swapchain default).
///
/// Note that `D3D12_BARRIER_LAYOUT_COMMON` and `D3D12_BARRIER_LAYOUT_PRESENT` share value `0`.
/// For swapchain image transitions to present, use [`translate_barrier_layout_for_resource`].
#[must_use]
pub const fn translate_barrier_layout(layout: D3d12BarrierLayout) -> VkImageLayout {
    translate_barrier_layout_for_resource(layout, false)
}

/// Translates `D3D12_BARRIER_LAYOUT` to Vulkan `VkImageLayout`, mapping `COMMON`/`PRESENT` (`0`)
/// to `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR` when `is_swapchain_present` is `true`.
#[must_use]
pub const fn translate_barrier_layout_for_resource(
    layout: D3d12BarrierLayout,
    is_swapchain_present: bool,
) -> VkImageLayout {
    match layout {
        D3d12BarrierLayout::UNDEFINED => VkImageLayout::UNDEFINED,
        D3d12BarrierLayout::COMMON => {
            if is_swapchain_present {
                VkImageLayout::PRESENT_SRC_KHR
            } else {
                VkImageLayout::GENERAL
            }
        }
        D3d12BarrierLayout::GENERIC_READ
        | D3d12BarrierLayout::DIRECT_QUEUE_GENERIC_READ
        | D3d12BarrierLayout::COMPUTE_QUEUE_GENERIC_READ
        | D3d12BarrierLayout::DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE
        | D3d12BarrierLayout::UNORDERED_ACCESS
        | D3d12BarrierLayout::DIRECT_QUEUE_UNORDERED_ACCESS
        | D3d12BarrierLayout::COMPUTE_QUEUE_UNORDERED_ACCESS
        | D3d12BarrierLayout::DIRECT_QUEUE_COMMON
        | D3d12BarrierLayout::COMPUTE_QUEUE_COMMON
        | D3d12BarrierLayout::VIDEO_PROCESS_READ
        | D3d12BarrierLayout::VIDEO_PROCESS_WRITE => VkImageLayout::GENERAL,
        D3d12BarrierLayout::RENDER_TARGET => VkImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        D3d12BarrierLayout::DEPTH_STENCIL_WRITE => VkImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        D3d12BarrierLayout::DEPTH_STENCIL_READ => VkImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        D3d12BarrierLayout::SHADER_RESOURCE
        | D3d12BarrierLayout::DIRECT_QUEUE_SHADER_RESOURCE
        | D3d12BarrierLayout::COMPUTE_QUEUE_SHADER_RESOURCE => {
            VkImageLayout::SHADER_READ_ONLY_OPTIMAL
        }
        D3d12BarrierLayout::COPY_SOURCE
        | D3d12BarrierLayout::RESOLVE_SOURCE
        | D3d12BarrierLayout::DIRECT_QUEUE_COPY_SOURCE
        | D3d12BarrierLayout::COMPUTE_QUEUE_COPY_SOURCE => VkImageLayout::TRANSFER_SRC_OPTIMAL,
        D3d12BarrierLayout::COPY_DEST
        | D3d12BarrierLayout::RESOLVE_DEST
        | D3d12BarrierLayout::DIRECT_QUEUE_COPY_DEST
        | D3d12BarrierLayout::COMPUTE_QUEUE_COPY_DEST => VkImageLayout::TRANSFER_DST_OPTIMAL,
        D3d12BarrierLayout::SHADING_RATE_SOURCE => {
            VkImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
        }
        D3d12BarrierLayout::VIDEO_DECODE_READ => VkImageLayout::VIDEO_DECODE_SRC_KHR,
        D3d12BarrierLayout::VIDEO_DECODE_WRITE => VkImageLayout::VIDEO_DECODE_DST_KHR,
        D3d12BarrierLayout::VIDEO_ENCODE_READ => VkImageLayout::VIDEO_ENCODE_SRC_KHR,
        D3d12BarrierLayout::VIDEO_ENCODE_WRITE => VkImageLayout::VIDEO_ENCODE_DST_KHR,
        _ => VkImageLayout::GENERAL,
    }
}

/// Returns the full set of `VkAccessFlags2` allowed for `stage_mask` per Vulkan Synchronization2.
#[must_use]
pub const fn valid_access_mask_for_stages(stage_mask: VkPipelineStageFlags2) -> VkAccessFlags2 {
    let s = stage_mask.0;
    if s == 0 {
        return VkAccessFlags2::NONE;
    }

    // TOP_OF_PIPE and BOTTOM_OF_PIPE cannot take any access bits when used alone.
    let concrete = s & !(VkPipelineStageFlags2::TOP_OF_PIPE_BIT.0
        | VkPipelineStageFlags2::BOTTOM_OF_PIPE_BIT.0);
    if concrete == 0 {
        return VkAccessFlags2::NONE;
    }

    if (concrete & VkPipelineStageFlags2::ALL_COMMANDS_BIT.0) != 0 {
        return VkAccessFlags2(u64::MAX);
    }

    // MEMORY_READ and MEMORY_WRITE are valid with any concrete execution stage.
    let mut allowed: u64 = VkAccessFlags2::MEMORY_READ_BIT.0 | VkAccessFlags2::MEMORY_WRITE_BIT.0;

    let shader_common = VkAccessFlags2::UNIFORM_READ_BIT.0
        | VkAccessFlags2::SHADER_READ_BIT.0
        | VkAccessFlags2::SHADER_WRITE_BIT.0
        | VkAccessFlags2::SHADER_SAMPLED_READ_BIT.0
        | VkAccessFlags2::SHADER_STORAGE_READ_BIT.0
        | VkAccessFlags2::SHADER_STORAGE_WRITE_BIT.0
        | VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR.0;

    let all_graphics_access = VkAccessFlags2::INDIRECT_COMMAND_READ_BIT.0
        | VkAccessFlags2::INDEX_READ_BIT.0
        | VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT.0
        | shader_common
        | VkAccessFlags2::INPUT_ATTACHMENT_READ_BIT.0
        | VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT.0
        | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0
        | VkAccessFlags2::COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT.0
        | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT.0
        | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0
        | VkAccessFlags2::TRANSFORM_FEEDBACK_WRITE_BIT_EXT.0
        | VkAccessFlags2::TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT.0
        | VkAccessFlags2::TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT.0
        | VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR.0
        | VkAccessFlags2::FRAGMENT_DENSITY_MAP_READ_BIT_EXT.0
        | VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT.0;

    if (concrete & VkPipelineStageFlags2::ALL_GRAPHICS_BIT.0) != 0 {
        allowed |= all_graphics_access;
    }
    if (concrete & VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0) != 0 {
        allowed |= VkAccessFlags2::INDIRECT_COMMAND_READ_BIT.0
            | VkAccessFlags2::TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT.0;
    }
    if (concrete
        & (VkPipelineStageFlags2::INDEX_INPUT_BIT.0 | VkPipelineStageFlags2::VERTEX_INPUT_BIT.0))
        != 0
    {
        allowed |= VkAccessFlags2::INDEX_READ_BIT.0;
    }
    if (concrete
        & (VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT.0
            | VkPipelineStageFlags2::VERTEX_INPUT_BIT.0))
        != 0
    {
        allowed |= VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT.0;
    }
    if (concrete
        & (VkPipelineStageFlags2::VERTEX_SHADER_BIT.0
            | VkPipelineStageFlags2::TESSELLATION_CONTROL_SHADER_BIT.0
            | VkPipelineStageFlags2::TESSELLATION_EVALUATION_SHADER_BIT.0
            | VkPipelineStageFlags2::GEOMETRY_SHADER_BIT.0
            | VkPipelineStageFlags2::TASK_SHADER_BIT_EXT.0
            | VkPipelineStageFlags2::MESH_SHADER_BIT_EXT.0
            | VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT.0
            | VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0))
        != 0
    {
        allowed |= shader_common;
    }
    if (concrete & VkPipelineStageFlags2::FRAGMENT_SHADER_BIT.0) != 0 {
        allowed |= shader_common | VkAccessFlags2::INPUT_ATTACHMENT_READ_BIT.0;
    }
    if (concrete & VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR.0) != 0 {
        allowed |= shader_common | VkAccessFlags2::SHADER_BINDING_TABLE_READ_BIT_KHR.0;
    }
    if (concrete
        & (VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT.0
            | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT.0))
        != 0
    {
        allowed |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT.0
            | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
    }
    if (concrete & VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0) != 0 {
        allowed |= VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT.0
            | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0
            | VkAccessFlags2::COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT.0;
    }
    if (concrete
        & (VkPipelineStageFlags2::ALL_TRANSFER_BIT.0
            | VkPipelineStageFlags2::COPY_BIT.0
            | VkPipelineStageFlags2::BLIT_BIT.0
            | VkPipelineStageFlags2::RESOLVE_BIT.0))
        != 0
    {
        allowed |= VkAccessFlags2::TRANSFER_READ_BIT.0 | VkAccessFlags2::TRANSFER_WRITE_BIT.0;
    }
    if (concrete & VkPipelineStageFlags2::CLEAR_BIT.0) != 0 {
        allowed |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
    }
    if (concrete & VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR.0) != 0 {
        allowed |= VkAccessFlags2::INDIRECT_COMMAND_READ_BIT.0
            | VkAccessFlags2::SHADER_READ_BIT.0
            | VkAccessFlags2::SHADER_SAMPLED_READ_BIT.0
            | VkAccessFlags2::SHADER_STORAGE_READ_BIT.0
            | VkAccessFlags2::TRANSFER_READ_BIT.0
            | VkAccessFlags2::TRANSFER_WRITE_BIT.0
            | VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR.0
            | VkAccessFlags2::ACCELERATION_STRUCTURE_WRITE_BIT_KHR.0;
    }
    if (concrete & VkPipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_BIT_KHR.0) != 0 {
        allowed |= VkAccessFlags2::TRANSFER_READ_BIT.0
            | VkAccessFlags2::TRANSFER_WRITE_BIT.0
            | VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR.0
            | VkAccessFlags2::ACCELERATION_STRUCTURE_WRITE_BIT_KHR.0;
    }
    if (concrete & VkPipelineStageFlags2::TRANSFORM_FEEDBACK_BIT_EXT.0) != 0 {
        allowed |= VkAccessFlags2::TRANSFORM_FEEDBACK_WRITE_BIT_EXT.0
            | VkAccessFlags2::TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT.0
            | VkAccessFlags2::TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT.0;
    }
    if (concrete & VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR.0) != 0 {
        allowed |= VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR.0;
    }
    if (concrete & VkPipelineStageFlags2::FRAGMENT_DENSITY_PROCESS_BIT_EXT.0) != 0 {
        allowed |= VkAccessFlags2::FRAGMENT_DENSITY_MAP_READ_BIT_EXT.0;
    }
    if (concrete & VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0) != 0 {
        allowed |= VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT.0;
    }
    if (concrete & VkPipelineStageFlags2::VIDEO_DECODE_BIT_KHR.0) != 0 {
        allowed |= VkAccessFlags2::VIDEO_DECODE_READ_BIT_KHR.0
            | VkAccessFlags2::VIDEO_DECODE_WRITE_BIT_KHR.0;
    }
    if (concrete & VkPipelineStageFlags2::VIDEO_ENCODE_BIT_KHR.0) != 0 {
        allowed |= VkAccessFlags2::VIDEO_ENCODE_READ_BIT_KHR.0
            | VkAccessFlags2::VIDEO_ENCODE_WRITE_BIT_KHR.0;
    }
    if (concrete & VkPipelineStageFlags2::HOST_BIT.0) != 0 {
        allowed |= VkAccessFlags2::HOST_READ_BIT.0 | VkAccessFlags2::HOST_WRITE_BIT.0;
    }

    VkAccessFlags2(allowed)
}

/// Strips any `access_mask` bits that are invalid for `stage_mask`, returning `(sanitized, stripped_bits)`.
#[inline]
#[must_use]
pub const fn sanitize_access_for_stages(
    stage_mask: VkPipelineStageFlags2,
    access_mask: VkAccessFlags2,
) -> (VkAccessFlags2, u64) {
    let valid = valid_access_mask_for_stages(stage_mask);
    let sanitized = access_mask.0 & valid.0;
    let stripped = access_mask.0 & !valid.0;
    (VkAccessFlags2(sanitized), stripped)
}

/// Translates `D3D12_BARRIER_ACCESS` to `VkAccessFlags2`, strictly sanitized against `stage_mask`.
#[must_use]
pub fn translate_barrier_access(
    access: D3d12BarrierAccess,
    stage_mask: VkPipelineStageFlags2,
    layout_hint: Option<D3d12BarrierLayout>,
    is_before: bool,
) -> VkAccessFlags2 {
    translate_barrier_access_inner(access, stage_mask, layout_hint, is_before, None).0
}

fn translate_barrier_access_inner(
    access: D3d12BarrierAccess,
    stage_mask: VkPipelineStageFlags2,
    layout_hint: Option<D3d12BarrierLayout>,
    is_before: bool,
    mut diagnostics: Option<&mut TranslationDiagnostics>,
) -> (VkAccessFlags2, u64) {
    if stage_mask.is_empty() {
        if access.0 != 0 && !access.contains(D3d12BarrierAccess::NO_ACCESS) {
            if let Some(diag) = diagnostics.as_deref_mut() {
                diag.stripped_incompatible_access_bits |= u64::from(access.0);
            }
        }
        return (VkAccessFlags2::NONE, 0);
    }

    if access.contains(D3d12BarrierAccess::NO_ACCESS) {
        let extra = access.0 & !D3d12BarrierAccess::NO_ACCESS.0;
        if extra != 0 {
            if let Some(diag) = diagnostics.as_deref_mut() {
                diag.sanitized_no_access_conflicts =
                    diag.sanitized_no_access_conflicts.saturating_add(1);
            }
        }
        return (VkAccessFlags2::NONE, 0);
    }

    // D3D12_BARRIER_ACCESS_COMMON == 0: implies layout/stage-compatible accesses.
    if access == D3d12BarrierAccess::COMMON {
        let common_vk = if is_before {
            VkAccessFlags2::MEMORY_WRITE_BIT
        } else if layout_hint.is_some_and(D3d12BarrierLayout::is_read_only) {
            VkAccessFlags2::MEMORY_READ_BIT
        } else {
            VkAccessFlags2::MEMORY_READ_BIT | VkAccessFlags2::MEMORY_WRITE_BIT
        };
        let (sanitized, stripped) = sanitize_access_for_stages(stage_mask, common_vk);
        if stripped != 0 {
            if let Some(diag) = diagnostics.as_deref_mut() {
                diag.stripped_incompatible_access_bits |= stripped;
            }
        }
        return (sanitized, stripped);
    }

    let raw = access.0;
    let mut vk: u64 = 0;

    if (raw & D3d12BarrierAccess::VERTEX_BUFFER.0) != 0 {
        vk |= VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::CONSTANT_BUFFER.0) != 0 {
        vk |= VkAccessFlags2::UNIFORM_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::INDEX_BUFFER.0) != 0 {
        vk |= VkAccessFlags2::INDEX_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::RENDER_TARGET.0) != 0 {
        vk |= VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT.0
            | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
    }
    if (raw & D3d12BarrierAccess::UNORDERED_ACCESS.0) != 0 {
        vk |=
            VkAccessFlags2::SHADER_STORAGE_READ_BIT.0 | VkAccessFlags2::SHADER_STORAGE_WRITE_BIT.0;
        if stage_mask.contains(VkPipelineStageFlags2::CLEAR_BIT) {
            vk |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
    }
    if (raw & D3d12BarrierAccess::DEPTH_STENCIL_WRITE.0) != 0 {
        vk |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT.0
            | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
    }
    if (raw & D3d12BarrierAccess::DEPTH_STENCIL_READ.0) != 0 {
        vk |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::SHADER_RESOURCE.0) != 0 {
        vk |= VkAccessFlags2::SHADER_SAMPLED_READ_BIT.0 | VkAccessFlags2::SHADER_STORAGE_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::STREAM_OUTPUT.0) != 0 {
        vk |= VkAccessFlags2::TRANSFORM_FEEDBACK_WRITE_BIT_EXT.0;
    }
    // INDIRECT_ARGUMENT and PREDICATION share bit 0x200 in d3d12.h.
    if (raw & D3d12BarrierAccess::INDIRECT_ARGUMENT.0) != 0 {
        vk |= VkAccessFlags2::INDIRECT_COMMAND_READ_BIT.0;
        if stage_mask.intersects(
            VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT
                | VkPipelineStageFlags2::ALL_GRAPHICS_BIT
                | VkPipelineStageFlags2::ALL_COMMANDS_BIT,
        ) {
            vk |= VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT.0;
        }
    }
    if (raw & D3d12BarrierAccess::COPY_DEST.0) != 0
        || (raw & D3d12BarrierAccess::RESOLVE_DEST.0) != 0
    {
        vk |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
    }
    if (raw & D3d12BarrierAccess::COPY_SOURCE.0) != 0
        || (raw & D3d12BarrierAccess::RESOLVE_SOURCE.0) != 0
    {
        vk |= VkAccessFlags2::TRANSFER_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::RAYTRACING_ACCELERATION_STRUCTURE_READ.0) != 0 {
        vk |= VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) != 0 {
        vk |= VkAccessFlags2::ACCELERATION_STRUCTURE_WRITE_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::SHADING_RATE_SOURCE.0) != 0 {
        vk |= VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_DECODE_READ.0) != 0 {
        vk |= VkAccessFlags2::VIDEO_DECODE_READ_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_DECODE_WRITE.0) != 0 {
        vk |= VkAccessFlags2::VIDEO_DECODE_WRITE_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_PROCESS_READ.0) != 0 {
        vk |= VkAccessFlags2::MEMORY_READ_BIT.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_PROCESS_WRITE.0) != 0 {
        vk |= VkAccessFlags2::MEMORY_WRITE_BIT.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_ENCODE_READ.0) != 0 {
        vk |= VkAccessFlags2::VIDEO_ENCODE_READ_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::VIDEO_ENCODE_WRITE.0) != 0 {
        vk |= VkAccessFlags2::VIDEO_ENCODE_WRITE_BIT_KHR.0;
    }
    if (raw & D3d12BarrierAccess::GLOBAL.0) != 0 {
        vk |= VkAccessFlags2::MEMORY_READ_BIT.0 | VkAccessFlags2::MEMORY_WRITE_BIT.0;
    }

    let (sanitized, stripped) = sanitize_access_for_stages(stage_mask, VkAccessFlags2(vk));
    if stripped != 0 {
        if let Some(diag) = diagnostics {
            diag.stripped_incompatible_access_bits |= stripped;
        }
    }
    (sanitized, stripped)
}

/// Converts a `D3D12_BARRIER_SUBRESOURCE_RANGE` into a `VkImageSubresourceRange`.
#[must_use]
pub fn translate_subresource_range(
    range: D3d12BarrierSubresourceRange,
    mip_levels: u32,
    array_layers: u32,
    full_aspect_mask: u32,
) -> VkImageSubresourceRange {
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    let aspect = if full_aspect_mask == 0 {
        VK_IMAGE_ASPECT_COLOR_BIT
    } else {
        full_aspect_mask
    };

    if range.num_mip_levels == 0 {
        if range.index_or_first_mip_level == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            return VkImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: VK_REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: VK_REMAINING_ARRAY_LAYERS,
            };
        }

        let idx = range.index_or_first_mip_level;
        let mip = idx % mips;
        let rem = idx / mips;
        let layer = rem % layers;
        let plane = rem / layers;
        return VkImageSubresourceRange {
            aspect_mask: aspect_for_plane_slice(aspect, plane, 1),
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
    }

    let level_count = if range.num_mip_levels == u32::MAX {
        VK_REMAINING_MIP_LEVELS
    } else {
        range.num_mip_levels
    };
    let layer_count = match range.num_array_slices {
        0 => 1,
        u32::MAX => VK_REMAINING_ARRAY_LAYERS,
        n => n,
    };

    VkImageSubresourceRange {
        aspect_mask: aspect_for_plane_slice(aspect, range.first_plane, range.num_planes),
        base_mip_level: range.index_or_first_mip_level,
        level_count,
        base_array_layer: range.first_array_slice,
        layer_count,
    }
}

#[must_use]
const fn aspect_for_plane_slice(full_aspect: u32, first_plane: u32, num_planes: u32) -> u32 {
    if (full_aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
    {
        return match (first_plane, num_planes) {
            (0, 1) => VK_IMAGE_ASPECT_DEPTH_BIT,
            (1, 1) => VK_IMAGE_ASPECT_STENCIL_BIT,
            (1, 0 | u32::MAX) => VK_IMAGE_ASPECT_STENCIL_BIT,
            _ => VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        };
    }
    if (full_aspect & (VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT)) != 0
        && num_planes == 1
    {
        return match first_plane {
            0 => VK_IMAGE_ASPECT_PLANE_0_BIT,
            1 => VK_IMAGE_ASPECT_PLANE_1_BIT,
            2 => VK_IMAGE_ASPECT_PLANE_2_BIT,
            _ => full_aspect,
        };
    }
    full_aspect
}

/// Translates a `D3D12_GLOBAL_BARRIER` into a Vulkan `VkMemoryBarrier2`.
#[must_use]
pub fn translate_global_barrier(
    barrier: &D3d12GlobalBarrier,
    queue_kind: BarrierQueueKind,
    caps: &Sync2DeviceCaps,
    diagnostics: Option<&mut TranslationDiagnostics>,
) -> VkMemoryBarrier2 {
    let mut diag_ref = diagnostics;
    let src_stage_mask = translate_barrier_sync_with_caps(
        barrier.sync_before,
        barrier.access_before,
        queue_kind,
        caps,
    );
    let dst_stage_mask = translate_barrier_sync_with_caps(
        barrier.sync_after,
        barrier.access_after,
        queue_kind,
        caps,
    );

    let (src_access_mask, _) = translate_barrier_access_inner(
        barrier.access_before,
        src_stage_mask,
        None,
        true,
        diag_ref.as_deref_mut(),
    );
    let (dst_access_mask, _) =
        translate_barrier_access_inner(barrier.access_after, dst_stage_mask, None, false, diag_ref);

    VkMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        p_next: ptr::null(),
        src_stage_mask,
        src_access_mask,
        dst_stage_mask,
        dst_access_mask,
    }
}

/// Translates a buffer barrier description into a Vulkan `VkBufferMemoryBarrier2`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn translate_buffer_barrier(
    sync_before: D3d12BarrierSync,
    sync_after: D3d12BarrierSync,
    access_before: D3d12BarrierAccess,
    access_after: D3d12BarrierAccess,
    vk_buffer: u64,
    offset: u64,
    size: u64,
    queue_kind: BarrierQueueKind,
    caps: &Sync2DeviceCaps,
    diagnostics: Option<&mut TranslationDiagnostics>,
) -> VkBufferMemoryBarrier2 {
    let mut diag_ref = diagnostics;
    let src_stage_mask =
        translate_barrier_sync_with_caps(sync_before, access_before, queue_kind, caps);
    let dst_stage_mask =
        translate_barrier_sync_with_caps(sync_after, access_after, queue_kind, caps);

    let (src_access_mask, _) = translate_barrier_access_inner(
        access_before,
        src_stage_mask,
        None,
        true,
        diag_ref.as_deref_mut(),
    );
    let (dst_access_mask, _) =
        translate_barrier_access_inner(access_after, dst_stage_mask, None, false, diag_ref);

    VkBufferMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        p_next: ptr::null(),
        src_stage_mask,
        src_access_mask,
        dst_stage_mask,
        dst_access_mask,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        buffer: vk_buffer,
        offset,
        size: if size == 0 { VK_WHOLE_SIZE } else { size },
    }
}

/// Translates a texture barrier description into a Vulkan Synchronization2 barrier.
///
/// Enforces Vulkan layout validation:
/// - If `D3D12_TEXTURE_BARRIER_FLAG_DISCARD` is set, forces `old_layout = UNDEFINED` and clears
///   `src_access_mask = NONE` (while preserving `src_stage_mask`).
/// - If `old_layout == UNDEFINED`, clears `src_access_mask = NONE`.
/// - If both `layout_before` and `layout_after` are `UNDEFINED` and `DISCARD` is not set, treats
///   the barrier as a D3D12 memory-access-only barrier: uses `resource.tracked_layout` for both
///   `old_layout` and `new_layout` if known, or emits a `VkMemoryBarrier2` when unknown so
///   `newLayout` is never `VK_IMAGE_LAYOUT_UNDEFINED`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn translate_texture_barrier(
    sync_before: D3d12BarrierSync,
    sync_after: D3d12BarrierSync,
    access_before: D3d12BarrierAccess,
    access_after: D3d12BarrierAccess,
    layout_before: D3d12BarrierLayout,
    layout_after: D3d12BarrierLayout,
    resource: TextureBarrierResourceInfo,
    subresources: D3d12BarrierSubresourceRange,
    flags: D3d12TextureBarrierFlags,
    queue_kind: BarrierQueueKind,
    caps: &Sync2DeviceCaps,
    diagnostics: Option<&mut TranslationDiagnostics>,
) -> TranslatedBarrier {
    let mut diag_ref = diagnostics;
    let discard = flags.contains(D3d12TextureBarrierFlags::DISCARD);

    let src_stage_mask =
        translate_barrier_sync_with_caps(sync_before, access_before, queue_kind, caps);
    let dst_stage_mask =
        translate_barrier_sync_with_caps(sync_after, access_after, queue_kind, caps);

    // Memory-access-only D3D12 texture barrier (LayoutBefore == LayoutAfter == UNDEFINED, no DISCARD).
    if layout_before == D3d12BarrierLayout::UNDEFINED
        && layout_after == D3d12BarrierLayout::UNDEFINED
        && !discard
    {
        let (src_access_mask, _) = translate_barrier_access_inner(
            access_before,
            src_stage_mask,
            None,
            true,
            diag_ref.as_deref_mut(),
        );
        let (dst_access_mask, _) =
            translate_barrier_access_inner(access_after, dst_stage_mask, None, false, diag_ref);
        if let Some(tracked) = resource.tracked_layout {
            if tracked != VkImageLayout::UNDEFINED {
                return TranslatedBarrier::Image(VkImageMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask,
                    src_access_mask,
                    dst_stage_mask,
                    dst_access_mask,
                    old_layout: tracked,
                    new_layout: tracked,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: resource.vk_image,
                    subresource_range: translate_subresource_range(
                        subresources,
                        resource.mip_levels,
                        resource.array_layers,
                        resource.aspect_mask,
                    ),
                });
            }
        }
        return TranslatedBarrier::Memory(VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask,
            src_access_mask,
            dst_stage_mask,
            dst_access_mask,
        });
    }

    let old_layout = if discard || layout_before == D3d12BarrierLayout::UNDEFINED {
        VkImageLayout::UNDEFINED
    } else {
        translate_barrier_layout_for_resource(layout_before, false)
    };

    let present_after = resource.is_swapchain && layout_after == D3d12BarrierLayout::PRESENT;
    let mut new_layout = if layout_after == D3d12BarrierLayout::UNDEFINED {
        if let Some(diag) = diag_ref.as_deref_mut() {
            diag.sanitized_undefined_new_layout =
                diag.sanitized_undefined_new_layout.saturating_add(1);
        }
        if old_layout == VkImageLayout::UNDEFINED {
            VkImageLayout::GENERAL
        } else {
            old_layout
        }
    } else {
        translate_barrier_layout_for_resource(layout_after, present_after)
    };

    // Guard against unknown layouts mapping to UNDEFINED.
    if new_layout == VkImageLayout::UNDEFINED {
        new_layout = VkImageLayout::GENERAL;
    }

    let (mut src_access_mask, _) = translate_barrier_access_inner(
        access_before,
        src_stage_mask,
        Some(layout_before),
        true,
        diag_ref.as_deref_mut(),
    );

    if old_layout == VkImageLayout::UNDEFINED && !src_access_mask.is_empty() {
        if let Some(diag) = diag_ref.as_deref_mut() {
            diag.stripped_incompatible_access_bits |= src_access_mask.0;
        }
        src_access_mask = VkAccessFlags2::NONE;
    }

    let (mut dst_access_mask, _) = translate_barrier_access_inner(
        access_after,
        dst_stage_mask,
        Some(layout_after),
        false,
        diag_ref.as_deref_mut(),
    );

    if (layout_after == D3d12BarrierLayout::UNDEFINED
        || new_layout == VkImageLayout::PRESENT_SRC_KHR)
        && !dst_access_mask.is_empty()
    {
        if let Some(diag) = diag_ref {
            diag.stripped_incompatible_access_bits |= dst_access_mask.0;
        }
        dst_access_mask = VkAccessFlags2::NONE;
    }

    TranslatedBarrier::Image(VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: ptr::null(),
        src_stage_mask,
        src_access_mask,
        dst_stage_mask,
        dst_access_mask,
        old_layout,
        new_layout,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image: resource.vk_image,
        subresource_range: translate_subresource_range(
            subresources,
            resource.mip_levels,
            resource.array_layers,
            resource.aspect_mask,
        ),
    })
}

// ============================================================================
// 5. Split-Barrier Aware Stateful Translator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SplitBarrierKey {
    Buffer {
        vk_buffer: u64,
        offset: u64,
        size: u64,
    },
    Texture {
        vk_image: u64,
        subresources: D3d12BarrierSubresourceRange,
    },
}

#[derive(Debug, Clone, Copy)]
enum PendingSplitBarrier {
    Buffer {
        sync_before: D3d12BarrierSync,
        access_before: D3d12BarrierAccess,
        access_after: D3d12BarrierAccess,
        resource: BufferBarrierResourceInfo,
        offset: u64,
        size: u64,
    },
    Texture {
        sync_before: D3d12BarrierSync,
        access_before: D3d12BarrierAccess,
        access_after: D3d12BarrierAccess,
        layout_before: D3d12BarrierLayout,
        layout_after: D3d12BarrierLayout,
        resource: TextureBarrierResourceInfo,
        subresources: D3d12BarrierSubresourceRange,
        flags: D3d12TextureBarrierFlags,
    },
}

/// Maximum open split-barrier `Begin` entries retained before auto-flushing.
pub const MAX_PENDING_SPLIT_BARRIERS: usize = 4_096;
/// Maximum barrier entries accepted in a single raw `D3D12_BARRIER_GROUP`.
pub const MAX_BARRIERS_PER_GROUP: usize = 65_536;

fn is_valid_barrier_slice_ptr<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 || count > MAX_BARRIERS_PER_GROUP {
        return false;
    }
    let addr = ptr as usize;
    #[cfg(target_pointer_width = "64")]
    const MAX_USER_ADDR: usize = 0x0000_8000_0000_0000;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_USER_ADDR: usize = usize::MAX;
    if !(0x10000..MAX_USER_ADDR).contains(&addr) {
        return false;
    }
    if addr % std::mem::align_of::<T>() != 0 {
        return false;
    }
    let Some(bytes) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    if bytes > isize::MAX as usize {
        return false;
    }
    addr.checked_add(bytes)
        .is_some_and(|end| end <= MAX_USER_ADDR)
}

/// Stateful D3D12 Enhanced Barriers translator that pairs split barriers
/// (`D3D12_BARRIER_SYNC_SPLIT`) and translates barrier groups into Vulkan `VkDependencyInfo` batches.
#[derive(Debug, Clone)]
pub struct EnhancedBarrierTranslator {
    pub queue_kind: BarrierQueueKind,
    pub caps: Sync2DeviceCaps,
    pending_splits: BTreeMap<SplitBarrierKey, PendingSplitBarrier>,
    pub diagnostics: TranslationDiagnostics,
}

impl Default for EnhancedBarrierTranslator {
    fn default() -> Self {
        Self::new(BarrierQueueKind::Direct, Sync2DeviceCaps::default())
    }
}

impl EnhancedBarrierTranslator {
    #[must_use]
    pub fn new(queue_kind: BarrierQueueKind, caps: Sync2DeviceCaps) -> Self {
        Self {
            queue_kind,
            caps,
            pending_splits: BTreeMap::new(),
            diagnostics: TranslationDiagnostics::default(),
        }
    }

    /// Number of currently open split-barrier `Begin` operations awaiting their matching `End`.
    #[must_use]
    pub fn pending_split_count(&self) -> usize {
        self.pending_splits.len()
    }

    /// Translates a slice of pure-Rust [`EnhancedBarrierDesc`] operations into a batch.
    pub fn translate_descs(&mut self, descs: &[EnhancedBarrierDesc]) -> TranslatedBarrierBatch {
        let mut batch = TranslatedBarrierBatch::default();
        for &desc in descs {
            self.push_desc(desc, &mut batch);
        }
        batch.diagnostics = self.diagnostics;
        batch
    }

    /// Translates raw FFI `D3D12_BARRIER_GROUP` structs into a Vulkan Synchronization2 batch.
    ///
    /// # Safety
    /// Every non-empty `D3D12_BARRIER_GROUP` in `groups` must have a valid `barriers` pointer for
    /// `num_barriers` elements matching its `barrier_type`.
    pub unsafe fn translate_barrier_groups<FTex, FBuf>(
        &mut self,
        groups: &[D3d12BarrierGroup],
        mut resolve_texture: FTex,
        mut resolve_buffer: FBuf,
    ) -> TranslatedBarrierBatch
    where
        FTex: FnMut(*mut c_void) -> TextureBarrierResourceInfo,
        FBuf: FnMut(*mut c_void) -> BufferBarrierResourceInfo,
    {
        let mut batch = TranslatedBarrierBatch::default();
        for group in groups {
            if group.num_barriers == 0 || group.barriers.raw.is_null() {
                continue;
            }
            let count = group.num_barriers as usize;
            match D3d12BarrierType::try_from_raw(group.barrier_type) {
                Some(D3d12BarrierType::Global) => {
                    if !is_valid_barrier_slice_ptr(group.barriers.p_global_barriers, count) {
                        continue;
                    }
                    let slice = std::slice::from_raw_parts(group.barriers.p_global_barriers, count);
                    for gb in slice {
                        self.push_desc(EnhancedBarrierDesc::Global(*gb), &mut batch);
                    }
                }
                Some(D3d12BarrierType::Texture) => {
                    if !is_valid_barrier_slice_ptr(group.barriers.p_texture_barriers, count) {
                        continue;
                    }
                    let slice =
                        std::slice::from_raw_parts(group.barriers.p_texture_barriers, count);
                    for tb in slice {
                        self.push_desc(
                            EnhancedBarrierDesc::Texture {
                                sync_before: tb.sync_before,
                                sync_after: tb.sync_after,
                                access_before: tb.access_before,
                                access_after: tb.access_after,
                                layout_before: tb.layout_before,
                                layout_after: tb.layout_after,
                                resource: resolve_texture(tb.p_resource),
                                subresources: tb.subresources,
                                flags: tb.flags,
                            },
                            &mut batch,
                        );
                    }
                }
                Some(D3d12BarrierType::Buffer) => {
                    if !is_valid_barrier_slice_ptr(group.barriers.p_buffer_barriers, count) {
                        continue;
                    }
                    let slice = std::slice::from_raw_parts(group.barriers.p_buffer_barriers, count);
                    for bb in slice {
                        self.push_desc(
                            EnhancedBarrierDesc::Buffer {
                                sync_before: bb.sync_before,
                                sync_after: bb.sync_after,
                                access_before: bb.access_before,
                                access_after: bb.access_after,
                                resource: resolve_buffer(bb.p_resource),
                                offset: bb.offset,
                                size: bb.size,
                            },
                            &mut batch,
                        );
                    }
                }
                None => {}
            }
        }
        batch.diagnostics = self.diagnostics;
        batch
    }

    /// Processes a single barrier operation, handling split-barrier pairing.
    pub fn push_desc(&mut self, desc: EnhancedBarrierDesc, batch: &mut TranslatedBarrierBatch) {
        match desc {
            EnhancedBarrierDesc::Global(gb) => {
                // Global barriers cannot be split per D3D12 spec; strip SPLIT if present.
                let sanitized = D3d12GlobalBarrier {
                    sync_before: gb.sync_before.difference(D3d12BarrierSync::SPLIT),
                    sync_after: gb.sync_after.difference(D3d12BarrierSync::SPLIT),
                    ..gb
                };
                batch.memory_barriers.push(translate_global_barrier(
                    &sanitized,
                    self.queue_kind,
                    &self.caps,
                    Some(&mut self.diagnostics),
                ));
            }
            EnhancedBarrierDesc::Buffer {
                sync_before,
                sync_after,
                access_before,
                access_after,
                resource,
                offset,
                size,
            } => {
                let key = SplitBarrierKey::Buffer {
                    vk_buffer: resource.vk_buffer,
                    offset,
                    size,
                };
                let role = SplitBarrierRole::classify(sync_before, sync_after);
                match role {
                    SplitBarrierRole::Begin => {
                        if let Some(prev) = self.pending_splits.remove(&key) {
                            self.diagnostics.split_conflicts_flushed =
                                self.diagnostics.split_conflicts_flushed.saturating_add(1);
                            self.emit_pending_split(prev, batch);
                        }
                        self.flush_pending_splits_if_full(batch);
                        self.pending_splits.insert(
                            key,
                            PendingSplitBarrier::Buffer {
                                sync_before: sync_before.difference(D3d12BarrierSync::SPLIT),
                                access_before,
                                access_after,
                                resource,
                                offset,
                                size,
                            },
                        );
                    }
                    SplitBarrierRole::End => {
                        if let Some(PendingSplitBarrier::Buffer {
                            sync_before: begin_sync,
                            access_before: begin_access_before,
                            access_after: begin_access_after,
                            ..
                        }) = self.pending_splits.remove(&key)
                        {
                            self.diagnostics.paired_split_barriers =
                                self.diagnostics.paired_split_barriers.saturating_add(1);
                            let merged_sync_before =
                                begin_sync | sync_before.difference(D3d12BarrierSync::SPLIT);
                            let eff_access_before = if access_before == D3d12BarrierAccess::COMMON
                                || access_before.contains(D3d12BarrierAccess::NO_ACCESS)
                            {
                                begin_access_before
                            } else {
                                access_before
                            };
                            let eff_access_after = if access_after
                                .contains(D3d12BarrierAccess::NO_ACCESS)
                                || (access_after == D3d12BarrierAccess::COMMON
                                    && !begin_access_after.contains(D3d12BarrierAccess::NO_ACCESS)
                                    && begin_access_after != D3d12BarrierAccess::COMMON)
                            {
                                begin_access_after
                            } else {
                                access_after
                            };
                            batch.buffer_barriers.push(translate_buffer_barrier(
                                merged_sync_before,
                                sync_after.difference(D3d12BarrierSync::SPLIT),
                                eff_access_before,
                                eff_access_after,
                                resource.vk_buffer,
                                offset,
                                size,
                                self.queue_kind,
                                &self.caps,
                                Some(&mut self.diagnostics),
                            ));
                        } else {
                            // Cross-command-list split End: Begin already flushed writes/layout.
                            batch.buffer_barriers.push(translate_buffer_barrier(
                                D3d12BarrierSync::NONE,
                                sync_after.difference(D3d12BarrierSync::SPLIT),
                                D3d12BarrierAccess::NO_ACCESS,
                                access_after,
                                resource.vk_buffer,
                                offset,
                                size,
                                self.queue_kind,
                                &self.caps,
                                Some(&mut self.diagnostics),
                            ));
                        }
                    }
                    SplitBarrierRole::Normal | SplitBarrierRole::Both => {
                        if let Some(prev) = self.pending_splits.remove(&key) {
                            self.diagnostics.split_conflicts_flushed =
                                self.diagnostics.split_conflicts_flushed.saturating_add(1);
                            self.emit_pending_split(prev, batch);
                        }
                        batch.buffer_barriers.push(translate_buffer_barrier(
                            sync_before.difference(D3d12BarrierSync::SPLIT),
                            sync_after.difference(D3d12BarrierSync::SPLIT),
                            access_before,
                            access_after,
                            resource.vk_buffer,
                            offset,
                            size,
                            self.queue_kind,
                            &self.caps,
                            Some(&mut self.diagnostics),
                        ));
                    }
                }
            }
            EnhancedBarrierDesc::Texture {
                sync_before,
                sync_after,
                access_before,
                access_after,
                layout_before,
                layout_after,
                resource,
                subresources,
                flags,
            } => {
                let key = SplitBarrierKey::Texture {
                    vk_image: resource.vk_image,
                    subresources,
                };
                let role = SplitBarrierRole::classify(sync_before, sync_after);
                match role {
                    SplitBarrierRole::Begin => {
                        if let Some(prev) = self.pending_splits.remove(&key) {
                            self.diagnostics.split_conflicts_flushed =
                                self.diagnostics.split_conflicts_flushed.saturating_add(1);
                            self.emit_pending_split(prev, batch);
                        }
                        self.flush_pending_splits_if_full(batch);
                        self.pending_splits.insert(
                            key,
                            PendingSplitBarrier::Texture {
                                sync_before: sync_before.difference(D3d12BarrierSync::SPLIT),
                                access_before,
                                access_after,
                                layout_before,
                                layout_after,
                                resource,
                                subresources,
                                flags,
                            },
                        );
                    }
                    SplitBarrierRole::End => {
                        if let Some(PendingSplitBarrier::Texture {
                            sync_before: begin_sync,
                            access_before: begin_access_before,
                            access_after: begin_access_after,
                            layout_before: begin_layout_before,
                            layout_after: begin_layout_after,
                            flags: begin_flags,
                            ..
                        }) = self.pending_splits.remove(&key)
                        {
                            self.diagnostics.paired_split_barriers =
                                self.diagnostics.paired_split_barriers.saturating_add(1);
                            let merged_sync_before =
                                begin_sync | sync_before.difference(D3d12BarrierSync::SPLIT);
                            let eff_layout_before = if begin_layout_before
                                != D3d12BarrierLayout::UNDEFINED
                                || layout_before == D3d12BarrierLayout::UNDEFINED
                            {
                                begin_layout_before
                            } else {
                                layout_before
                            };
                            let eff_layout_after = if layout_after == D3d12BarrierLayout::UNDEFINED
                            {
                                begin_layout_after
                            } else {
                                layout_after
                            };
                            let eff_access_before = if access_before == D3d12BarrierAccess::COMMON
                                || access_before.contains(D3d12BarrierAccess::NO_ACCESS)
                            {
                                begin_access_before
                            } else {
                                access_before
                            };
                            let eff_access_after = if access_after
                                .contains(D3d12BarrierAccess::NO_ACCESS)
                                || (access_after == D3d12BarrierAccess::COMMON
                                    && !begin_access_after.contains(D3d12BarrierAccess::NO_ACCESS)
                                    && begin_access_after != D3d12BarrierAccess::COMMON)
                            {
                                begin_access_after
                            } else {
                                access_after
                            };
                            let translated = translate_texture_barrier(
                                merged_sync_before,
                                sync_after.difference(D3d12BarrierSync::SPLIT),
                                eff_access_before,
                                eff_access_after,
                                eff_layout_before,
                                eff_layout_after,
                                resource,
                                subresources,
                                flags | begin_flags,
                                self.queue_kind,
                                &self.caps,
                                Some(&mut self.diagnostics),
                            );
                            batch.push(translated);
                        } else {
                            // Cross-command-list split End: Begin already performed the transition
                            // to `layout_after` at the prior command-list flush boundary.
                            let post_layout = if layout_after == D3d12BarrierLayout::UNDEFINED {
                                layout_before
                            } else {
                                layout_after
                            };
                            let translated = translate_texture_barrier(
                                D3d12BarrierSync::NONE,
                                sync_after.difference(D3d12BarrierSync::SPLIT),
                                D3d12BarrierAccess::NO_ACCESS,
                                access_after,
                                post_layout,
                                post_layout,
                                resource,
                                subresources,
                                D3d12TextureBarrierFlags::NONE,
                                self.queue_kind,
                                &self.caps,
                                Some(&mut self.diagnostics),
                            );
                            batch.push(translated);
                        }
                    }
                    SplitBarrierRole::Normal | SplitBarrierRole::Both => {
                        if let Some(prev) = self.pending_splits.remove(&key) {
                            self.diagnostics.split_conflicts_flushed =
                                self.diagnostics.split_conflicts_flushed.saturating_add(1);
                            self.emit_pending_split(prev, batch);
                        }
                        let translated = translate_texture_barrier(
                            sync_before.difference(D3d12BarrierSync::SPLIT),
                            sync_after.difference(D3d12BarrierSync::SPLIT),
                            access_before,
                            access_after,
                            layout_before,
                            layout_after,
                            resource,
                            subresources,
                            flags,
                            self.queue_kind,
                            &self.caps,
                            Some(&mut self.diagnostics),
                        );
                        batch.push(translated);
                    }
                }
            }
        }
    }

    fn flush_pending_splits_if_full(&mut self, batch: &mut TranslatedBarrierBatch) {
        if self.pending_splits.len() < MAX_PENDING_SPLIT_BARRIERS {
            return;
        }
        let pending = std::mem::take(&mut self.pending_splits);
        for (_, item) in pending {
            self.diagnostics.unpaired_split_flushes =
                self.diagnostics.unpaired_split_flushes.saturating_add(1);
            self.emit_pending_split(item, batch);
        }
    }

    /// Flushes any unmatched `Begin` split barriers (for example at command-list end before
    /// `ExecuteCommandLists`) so required layout transitions and cache flushes still execute.
    pub fn flush_pending_splits(&mut self) -> TranslatedBarrierBatch {
        let mut batch = TranslatedBarrierBatch::default();
        let pending = std::mem::take(&mut self.pending_splits);
        for (_, item) in pending {
            self.diagnostics.unpaired_split_flushes =
                self.diagnostics.unpaired_split_flushes.saturating_add(1);
            self.emit_pending_split(item, &mut batch);
        }
        batch.diagnostics = self.diagnostics;
        batch
    }

    fn emit_pending_split(
        &mut self,
        item: PendingSplitBarrier,
        batch: &mut TranslatedBarrierBatch,
    ) {
        match item {
            PendingSplitBarrier::Buffer {
                sync_before,
                access_before,
                resource,
                offset,
                size,
                ..
            } => {
                batch.buffer_barriers.push(translate_buffer_barrier(
                    sync_before,
                    D3d12BarrierSync::NONE,
                    access_before,
                    D3d12BarrierAccess::NO_ACCESS,
                    resource.vk_buffer,
                    offset,
                    size,
                    self.queue_kind,
                    &self.caps,
                    Some(&mut self.diagnostics),
                ));
            }
            PendingSplitBarrier::Texture {
                sync_before,
                access_before,
                layout_before,
                layout_after,
                resource,
                subresources,
                flags,
                ..
            } => {
                let translated = translate_texture_barrier(
                    sync_before,
                    D3d12BarrierSync::NONE,
                    access_before,
                    D3d12BarrierAccess::NO_ACCESS,
                    layout_before,
                    layout_after,
                    resource,
                    subresources,
                    flags,
                    self.queue_kind,
                    &self.caps,
                    Some(&mut self.diagnostics),
                );
                batch.push(translated);
            }
        }
    }
}

// ============================================================================
// 6. Barrier Batch Coalescer
// ============================================================================

/// Summary metrics emitted by [`coalesce_barriers_with_stats`] and [`TranslatedBarrierBatch::coalesce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoalesceStats {
    pub input_count: usize,
    pub output_count: usize,
    pub dropped_noop_read_to_read: usize,
    pub dropped_empty_stage: usize,
    pub merged_global_barriers: usize,
    pub merged_resource_barriers: usize,
}

#[inline]
#[must_use]
const fn is_noop_memory_barrier(mb: &VkMemoryBarrier2) -> bool {
    if mb.src_stage_mask.0 == 0 || mb.dst_stage_mask.0 == 0 {
        return true;
    }
    let has_any_access = mb.src_access_mask.0 != 0 || mb.dst_access_mask.0 != 0;
    has_any_access && !mb.src_access_mask.has_write() && !mb.dst_access_mask.has_write()
}

#[inline]
#[must_use]
const fn is_noop_buffer_barrier(bb: &VkBufferMemoryBarrier2) -> bool {
    if bb.src_queue_family_index != bb.dst_queue_family_index {
        return false;
    }
    if bb.src_stage_mask.0 == 0 {
        return true;
    }
    if bb.dst_stage_mask.0 == 0 {
        return !bb.src_access_mask.has_write();
    }
    !bb.src_access_mask.has_write() && !bb.dst_access_mask.has_write()
}

#[inline]
#[must_use]
const fn is_noop_image_barrier(ib: &VkImageMemoryBarrier2) -> bool {
    if ib.src_queue_family_index != ib.dst_queue_family_index {
        return false;
    }
    // Layout changes and DISCARD transitions (old_layout == UNDEFINED) must always execute.
    if ib.old_layout.0 != ib.new_layout.0 || ib.old_layout.0 == VkImageLayout::UNDEFINED.0 {
        return false;
    }
    if ib.src_stage_mask.0 == 0 {
        return true;
    }
    if ib.dst_stage_mask.0 == 0 {
        return !ib.src_access_mask.has_write();
    }
    !ib.src_access_mask.has_write() && !ib.dst_access_mask.has_write()
}

#[inline]
#[must_use]
const fn same_buffer_target(a: &VkBufferMemoryBarrier2, b: &VkBufferMemoryBarrier2) -> bool {
    a.buffer == b.buffer
        && a.offset == b.offset
        && a.size == b.size
        && a.src_queue_family_index == b.src_queue_family_index
        && a.dst_queue_family_index == b.dst_queue_family_index
}

#[inline]
#[must_use]
fn same_image_transition(a: &VkImageMemoryBarrier2, b: &VkImageMemoryBarrier2) -> bool {
    a.image == b.image
        && a.subresource_range == b.subresource_range
        && a.old_layout == b.old_layout
        && a.new_layout == b.new_layout
        && a.src_queue_family_index == b.src_queue_family_index
        && a.dst_queue_family_index == b.dst_queue_family_index
}

/// Coalesces an ordered sequence of translated barriers:
/// - Drops redundant no-op barriers (empty stages or same-resource, same-layout, non-discard
///   read-to-read transitions without any write hazard).
/// - Merges adjacent global `VkMemoryBarrier2` barriers and adjacent identical-target
///   buffer/image barriers to reduce pipeline bubbles.
#[must_use]
pub fn coalesce_barriers(barriers: &[TranslatedBarrier]) -> Vec<TranslatedBarrier> {
    coalesce_barriers_with_stats(barriers).0
}

/// Coalesces an ordered sequence of translated barriers and returns detailed metrics.
#[must_use]
pub fn coalesce_barriers_with_stats(
    barriers: &[TranslatedBarrier],
) -> (Vec<TranslatedBarrier>, CoalesceStats) {
    let mut out = Vec::with_capacity(barriers.len());
    let mut stats = CoalesceStats {
        input_count: barriers.len(),
        ..Default::default()
    };

    for &barrier in barriers {
        match barrier {
            TranslatedBarrier::Memory(mb) => {
                if is_noop_memory_barrier(&mb) {
                    if mb.src_stage_mask.is_empty() || mb.dst_stage_mask.is_empty() {
                        stats.dropped_empty_stage += 1;
                    } else {
                        stats.dropped_noop_read_to_read += 1;
                    }
                    continue;
                }
                if let Some(TranslatedBarrier::Memory(prev)) = out.last_mut() {
                    prev.src_stage_mask |= mb.src_stage_mask;
                    prev.src_access_mask |= mb.src_access_mask;
                    prev.dst_stage_mask |= mb.dst_stage_mask;
                    prev.dst_access_mask |= mb.dst_access_mask;
                    stats.merged_global_barriers += 1;
                } else {
                    out.push(TranslatedBarrier::Memory(mb));
                }
            }
            TranslatedBarrier::Buffer(bb) => {
                if is_noop_buffer_barrier(&bb) {
                    if bb.src_stage_mask.is_empty() || bb.dst_stage_mask.is_empty() {
                        stats.dropped_empty_stage += 1;
                    } else {
                        stats.dropped_noop_read_to_read += 1;
                    }
                    continue;
                }
                if let Some(TranslatedBarrier::Buffer(prev)) = out.last_mut() {
                    if same_buffer_target(prev, &bb) {
                        prev.src_stage_mask |= bb.src_stage_mask;
                        prev.src_access_mask |= bb.src_access_mask;
                        prev.dst_stage_mask |= bb.dst_stage_mask;
                        prev.dst_access_mask |= bb.dst_access_mask;
                        stats.merged_resource_barriers += 1;
                        continue;
                    }
                }
                out.push(TranslatedBarrier::Buffer(bb));
            }
            TranslatedBarrier::Image(ib) => {
                if is_noop_image_barrier(&ib) {
                    if ib.src_stage_mask.is_empty() || ib.dst_stage_mask.is_empty() {
                        stats.dropped_empty_stage += 1;
                    } else {
                        stats.dropped_noop_read_to_read += 1;
                    }
                    continue;
                }
                if let Some(TranslatedBarrier::Image(prev)) = out.last_mut() {
                    if same_image_transition(prev, &ib) {
                        prev.src_stage_mask |= ib.src_stage_mask;
                        prev.src_access_mask |= ib.src_access_mask;
                        prev.dst_stage_mask |= ib.dst_stage_mask;
                        prev.dst_access_mask |= ib.dst_access_mask;
                        stats.merged_resource_barriers += 1;
                        continue;
                    }
                }
                out.push(TranslatedBarrier::Image(ib));
            }
        }
    }

    stats.output_count = out.len();
    (out, stats)
}

// ============================================================================
// 7. Comprehensive CPU Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_constants_match_official_spec() {
        assert_eq!(D3D12_BARRIER_LAYOUT_UNDEFINED.0, 0xffff_ffff);
        assert_eq!(D3D12_BARRIER_LAYOUT_COMMON.0, 0);
        assert_eq!(D3D12_BARRIER_LAYOUT_PRESENT.0, 0);
        assert_eq!(D3D12_BARRIER_LAYOUT_GENERIC_READ.0, 1);
        assert_eq!(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON.0, 18);
        assert_eq!(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0, 24);
        assert_eq!(
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE.0,
            31
        );

        assert_eq!(D3D12_BARRIER_SYNC_NONE.0, 0);
        assert_eq!(D3D12_BARRIER_SYNC_ALL.0, 0x1);
        assert_eq!(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0, 0x800);
        assert_eq!(D3D12_BARRIER_SYNC_PREDICATION.0, 0x800);
        assert_eq!(
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0,
            0x4000
        );
        assert_eq!(
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0,
            0x80_0000
        );
        assert_eq!(
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0,
            0x100_0000
        );
        assert_eq!(D3D12_BARRIER_SYNC_SPLIT.0, 0x8000_0000);

        assert_eq!(D3D12_BARRIER_ACCESS_COMMON.0, 0);
        assert_eq!(D3D12_BARRIER_ACCESS_NO_ACCESS.0, 0x8000_0000);
        assert_eq!(D3D12_BARRIER_ACCESS_GLOBAL.0, 0x4000_0000);
        assert_eq!(D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0, 0x1);
    }

    #[test]
    fn sync_mapping_covers_every_required_scope() {
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_NONE),
            VK_PIPELINE_STAGE_2_NONE
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_ALL),
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_DRAW),
            VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_INDEX_INPUT),
            VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_VERTEX_SHADING),
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_PIXEL_SHADING),
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_DEPTH_STENCIL),
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_RENDER_TARGET),
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_COMPUTE_SHADING),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_RAYTRACING),
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_COPY),
            VK_PIPELINE_STAGE_2_COPY_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_RESOLVE),
            VK_PIPELINE_STAGE_2_RESOLVE_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT),
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                | VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE),
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE),
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR
        );
        assert_eq!(
            translate_barrier_sync(
                D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
            ),
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COPY_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_SPLIT),
            VK_PIPELINE_STAGE_2_NONE
        );
    }

    #[test]
    fn sync_mapping_handles_combined_scopes_and_queue_clamping() {
        let caps = Sync2DeviceCaps::default();
        let combined = D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        assert_eq!(
            translate_barrier_sync(combined),
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );

        // Stream output and shading rate source promote their respective stages cleanly.
        let vtx_so = translate_barrier_sync_with_caps(
            D3D12_BARRIER_SYNC_VERTEX_SHADING,
            D3D12_BARRIER_ACCESS_STREAM_OUTPUT,
            BarrierQueueKind::Direct,
            &caps,
        );
        assert!(vtx_so.contains(VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT));

        let px_vrs = translate_barrier_sync_with_caps(
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
            BarrierQueueKind::Direct,
            &caps,
        );
        assert!(px_vrs.contains(VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR));

        // Dedicated compute and copy queues must never receive graphics stages.
        let copy_q = translate_barrier_sync_with_caps(
            D3D12_BARRIER_SYNC_DRAW | D3D12_BARRIER_SYNC_COPY,
            D3d12BarrierAccess::COPY_DEST,
            BarrierQueueKind::Copy,
            &caps,
        );
        assert_eq!(copy_q, VK_PIPELINE_STAGE_2_COPY_BIT);

        let compute_q = translate_barrier_sync_with_caps(
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            BarrierQueueKind::Compute,
            &caps,
        );
        assert_eq!(compute_q, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

    #[test]
    fn layout_mapping_covers_all_standard_and_queue_specific_layouts() {
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_UNDEFINED),
            VK_IMAGE_LAYOUT_UNDEFINED
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMMON),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout_for_resource(D3D12_BARRIER_LAYOUT_PRESENT, true),
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_GENERIC_READ),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COPY_SOURCE),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COPY_DEST),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_RESOLVE_DEST),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE),
            VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            translate_barrier_layout(
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE
            ),
            VK_IMAGE_LAYOUT_GENERAL
        );
    }

    #[test]
    fn access_mapping_and_strict_sanitization() {
        // NO_ACCESS always produces VK_ACCESS_2_NONE regardless of stage.
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                None,
                true
            ),
            VK_ACCESS_2_NONE
        );

        // Incompatible access bits when stage == NONE are stripped cleanly.
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_RENDER_TARGET | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                VK_PIPELINE_STAGE_2_NONE,
                None,
                true
            ),
            VK_ACCESS_2_NONE
        );

        // Incompatible access bits for COPY stage (e.g. RENDER_TARGET) are stripped while COPY_DEST stays.
        let mut diag = TranslationDiagnostics::default();
        let bb = translate_buffer_barrier(
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_VERTEX_SHADING,
            D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            0x1234,
            0,
            4096,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            Some(&mut diag),
        );
        assert_eq!(bb.src_stage_mask, VK_PIPELINE_STAGE_2_COPY_BIT);
        assert_eq!(bb.src_access_mask, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        assert_eq!(
            bb.dst_stage_mask,
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
        );
        assert_eq!(bb.dst_access_mask, VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
        assert!(diag.stripped_incompatible_access_bits != 0);

        // Verify RTAS access bits pass validation with RTAS stages.
        let rt_build = translate_buffer_barrier(
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_RAYTRACING,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            0x9999,
            0,
            u64::MAX,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        );
        assert_eq!(
            rt_build.src_stage_mask,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
        );
        assert_eq!(
            rt_build.src_access_mask,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
        );
        assert_eq!(
            rt_build.dst_stage_mask,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
        );
        assert_eq!(
            rt_build.dst_access_mask,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    }

    #[test]
    fn discard_and_undefined_layout_rules() {
        let mut diag = TranslationDiagnostics::default();
        let res = TextureBarrierResourceInfo {
            vk_image: 0xAA,
            mip_levels: 4,
            array_layers: 2,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: None,
        };

        // Even if caller supplies a prior layout and write access, DISCARD forces old_layout = UNDEFINED
        // and clears src_access_mask to NONE while keeping src_stage_mask.
        let discarded = translate_texture_barrier(
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            Some(&mut diag),
        );
        match discarded {
            TranslatedBarrier::Image(ib) => {
                assert_eq!(ib.old_layout, VK_IMAGE_LAYOUT_UNDEFINED);
                assert_eq!(ib.new_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                assert_eq!(
                    ib.src_stage_mask,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                );
                assert_eq!(ib.src_access_mask, VK_ACCESS_2_NONE);
                assert_eq!(
                    ib.dst_stage_mask,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                );
                assert_eq!(
                    ib.dst_access_mask,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                );
            }
            other => panic!("expected image barrier, got {other:?}"),
        }

        // UNDEFINED -> UNDEFINED without DISCARD and without tracked_layout lowers to VkMemoryBarrier2
        // so Vulkan never receives invalid newLayout == UNDEFINED.
        let mem_only = translate_texture_barrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        );
        match mem_only {
            TranslatedBarrier::Memory(mb) => {
                assert_eq!(mb.src_stage_mask, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                assert_eq!(
                    mb.src_access_mask,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                );
                assert_eq!(mb.dst_stage_mask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
                assert_eq!(
                    mb.dst_access_mask,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                );
            }
            other => panic!("expected memory barrier for UNDEFINED->UNDEFINED, got {other:?}"),
        }

        // Invalid non-UNDEFINED -> UNDEFINED sanitizes new_layout and clears dst_access.
        let bad_after = translate_texture_barrier(
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_COPY_DEST,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            Some(&mut diag),
        );
        match bad_after {
            TranslatedBarrier::Image(ib) => {
                assert_eq!(ib.old_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                assert_eq!(ib.new_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                assert_eq!(ib.dst_access_mask, VK_ACCESS_2_NONE);
            }
            other => panic!("expected sanitized image barrier, got {other:?}"),
        }
        assert_eq!(diag.sanitized_undefined_new_layout, 1);
    }

    #[test]
    fn subresource_range_decoding() {
        let all = translate_subresource_range(
            D3d12BarrierSubresourceRange::all(),
            5,
            3,
            VK_IMAGE_ASPECT_COLOR_BIT,
        );
        assert_eq!(all.level_count, VK_REMAINING_MIP_LEVELS);
        assert_eq!(all.layer_count, VK_REMAINING_ARRAY_LAYERS);
        assert_eq!(all.aspect_mask, VK_IMAGE_ASPECT_COLOR_BIT);

        // Flat index: 4 mips, 2 layers, depth+stencil => subresource = mip + slice*4 + plane*8.
        // Index 13 = mip 1, slice 1, plane 1 (stencil).
        let single_stencil = translate_subresource_range(
            D3d12BarrierSubresourceRange::single_subresource(13),
            4,
            2,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        );
        assert_eq!(single_stencil.base_mip_level, 1);
        assert_eq!(single_stencil.level_count, 1);
        assert_eq!(single_stencil.base_array_layer, 1);
        assert_eq!(single_stencil.layer_count, 1);
        assert_eq!(single_stencil.aspect_mask, VK_IMAGE_ASPECT_STENCIL_BIT);

        // Explicit range selecting depth plane across mips 1..3 and slices 2..4.
        let ranged = translate_subresource_range(
            D3d12BarrierSubresourceRange::range(1, 2, 2, 2, 0, 1),
            4,
            6,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        );
        assert_eq!(ranged.base_mip_level, 1);
        assert_eq!(ranged.level_count, 2);
        assert_eq!(ranged.base_array_layer, 2);
        assert_eq!(ranged.layer_count, 2);
        assert_eq!(ranged.aspect_mask, VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    #[test]
    fn split_barrier_pairing_and_unpaired_flush() {
        let mut translator = EnhancedBarrierTranslator::default();
        let tex = TextureBarrierResourceInfo {
            vk_image: 0x1001,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: None,
        };
        let buf = BufferBarrierResourceInfo { vk_buffer: 0x2002 };

        let ops = [
            // Begin split on texture
            EnhancedBarrierDesc::Texture {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_SPLIT,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                resource: tex,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            // Unrelated buffer split begin (left unpaired until flush)
            EnhancedBarrierDesc::Buffer {
                sync_before: D3D12_BARRIER_SYNC_COPY,
                sync_after: D3D12_BARRIER_SYNC_SPLIT,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
                access_after: D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
                resource: buf,
                offset: 0,
                size: 1024,
            },
            // End split on texture
            EnhancedBarrierDesc::Texture {
                sync_before: D3D12_BARRIER_SYNC_SPLIT,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                resource: tex,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        ];

        let batch = translator.translate_descs(&ops);
        assert_eq!(batch.image_barriers.len(), 1);
        assert_eq!(batch.buffer_barriers.len(), 0);
        assert_eq!(translator.pending_split_count(), 1);
        assert_eq!(translator.diagnostics.paired_split_barriers, 1);

        let ib = batch.image_barriers[0];
        assert_eq!(ib.src_stage_mask, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        assert_eq!(
            ib.src_access_mask,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
        assert_eq!(ib.dst_stage_mask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        assert_eq!(
            ib.dst_access_mask,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        assert_eq!(ib.old_layout, VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(ib.new_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        // Flush remaining pending split at ExecuteCommandLists boundary.
        let flushed = translator.flush_pending_splits();
        assert_eq!(translator.pending_split_count(), 0);
        assert_eq!(translator.diagnostics.unpaired_split_flushes, 1);
        assert_eq!(flushed.buffer_barriers.len(), 1);
        assert_eq!(
            flushed.buffer_barriers[0].src_stage_mask,
            VK_PIPELINE_STAGE_2_COPY_BIT
        );
        assert_eq!(
            flushed.buffer_barriers[0].dst_stage_mask,
            VK_PIPELINE_STAGE_2_NONE
        );
        assert_eq!(flushed.buffer_barriers[0].dst_access_mask, VK_ACCESS_2_NONE);
    }

    #[test]
    fn coalescer_drops_read_after_read_but_preserves_read_after_write_and_merges_global() {
        let caps = Sync2DeviceCaps::default();
        let tex_res = TextureBarrierResourceInfo {
            vk_image: 0x5000,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: None,
        };

        // 1) Read-after-read same layout, no discard -> dropped.
        let rar_tex = translate_texture_barrier(
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            tex_res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
            BarrierQueueKind::Direct,
            &caps,
            None,
        );

        // 2) Read-after-read with DISCARD -> must be preserved (old_layout == UNDEFINED).
        let discard_tex = translate_texture_barrier(
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            tex_res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            BarrierQueueKind::Direct,
            &caps,
            None,
        );

        // 3) Read-after-write on same UNORDERED_ACCESS layout -> must be preserved.
        let raw_tex = translate_texture_barrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            tex_res,
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
            BarrierQueueKind::Direct,
            &caps,
            None,
        );

        // 4) Two adjacent global memory barriers -> merged into one.
        let g1 = TranslatedBarrier::Memory(translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            },
            BarrierQueueKind::Direct,
            &caps,
            None,
        ));
        let g2 = TranslatedBarrier::Memory(translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY,
                sync_after: D3D12_BARRIER_SYNC_VERTEX_SHADING,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
                access_after: D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
            },
            BarrierQueueKind::Direct,
            &caps,
            None,
        ));

        // 5) Read-after-read global barrier -> dropped.
        let g_rar = TranslatedBarrier::Memory(translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_VERTEX_SHADING,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            },
            BarrierQueueKind::Direct,
            &caps,
            None,
        ));

        let (coalesced, stats) =
            coalesce_barriers_with_stats(&[rar_tex, discard_tex, raw_tex, g1, g_rar, g2]);

        assert_eq!(stats.input_count, 6);
        assert_eq!(stats.dropped_noop_read_to_read, 2);
        assert_eq!(stats.merged_global_barriers, 1);
        assert_eq!(stats.output_count, 3);

        assert!(matches!(coalesced[0], TranslatedBarrier::Image(_)));
        assert!(matches!(coalesced[1], TranslatedBarrier::Image(_)));
        match coalesced[2] {
            TranslatedBarrier::Memory(mb) => {
                assert_eq!(
                    mb.src_stage_mask,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT
                );
                assert_eq!(
                    mb.dst_stage_mask,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                        | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                        | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
                );
                assert!(mb.src_access_mask.contains(VK_ACCESS_2_TRANSFER_WRITE_BIT));
                assert!(mb
                    .src_access_mask
                    .contains(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
                assert!(mb
                    .dst_access_mask
                    .contains(VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT));
            }
            other => panic!("expected merged global barrier, got {other:?}"),
        }
    }

    #[test]
    fn ffi_barrier_groups_translate_and_coalesce_batch() {
        let g = [D3d12GlobalBarrier {
            sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        }];
        let t = [
            D3d12TextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                p_resource: 0xABCD as *mut c_void,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            D3d12TextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_NONE,
                sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED,
                layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                p_resource: 0xBEEF as *mut c_void,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        ];
        let b = [D3d12BufferBarrier {
            sync_before: D3D12_BARRIER_SYNC_INDEX_INPUT,
            sync_after: D3D12_BARRIER_SYNC_VERTEX_SHADING,
            access_before: D3D12_BARRIER_ACCESS_INDEX_BUFFER,
            access_after: D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
            p_resource: 0xCAFE as *mut c_void,
            offset: 0,
            size: 2048,
        }];

        let groups = [
            D3d12BarrierGroup::global(&g),
            D3d12BarrierGroup::texture(&t),
            D3d12BarrierGroup::buffer(&b),
        ];

        let mut translator = EnhancedBarrierTranslator::default();
        let mut batch = unsafe {
            translator.translate_barrier_groups(
                &groups,
                |p| TextureBarrierResourceInfo {
                    vk_image: p as u64,
                    ..Default::default()
                },
                |p| BufferBarrierResourceInfo {
                    vk_buffer: p as u64,
                },
            )
        };

        assert_eq!(batch.total_barriers(), 4);
        let cstats = batch.coalesce();
        // Both the read-to-read texture barrier and the read-to-read buffer barrier drop.
        assert_eq!(cstats.dropped_noop_read_to_read, 2);
        assert_eq!(batch.total_barriers(), 2);

        let dep = batch.as_vk_dependency_info();
        assert_eq!(dep.s_type, VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        assert_eq!(dep.memory_barrier_count, 1);
        assert_eq!(dep.buffer_memory_barrier_count, 0);
        assert_eq!(dep.image_memory_barrier_count, 1);
        assert!(!dep.p_memory_barriers.is_null());
        assert!(dep.p_buffer_memory_barriers.is_null());
        assert!(!dep.p_image_memory_barriers.is_null());
    }

    #[test]
    fn exhaustive_sync_access_and_video_layout_mappings() {
        let caps = Sync2DeviceCaps::default();
        let core_caps = Sync2DeviceCaps::core_1_3();

        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_ALL_SHADING),
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
                | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_NON_PIXEL_SHADING),
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_VIDEO_DECODE),
            VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_VIDEO_PROCESS),
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_VIDEO_ENCODE),
            VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR
        );
        assert_eq!(
            translate_barrier_sync(D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );
        assert_eq!(
            translate_barrier_sync_with_caps(
                D3D12_BARRIER_SYNC_PREDICATION,
                D3D12_BARRIER_ACCESS_PREDICATION,
                BarrierQueueKind::Direct,
                &core_caps,
            ),
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
        );

        // Video and fallback layouts.
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ),
            VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE),
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ),
            VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE),
            VK_IMAGE_LAYOUT_VIDEO_ENCODE_DST_KHR
        );
        assert_eq!(
            translate_barrier_layout(D3d12BarrierLayout(30)),
            VK_IMAGE_LAYOUT_GENERAL
        );

        // Verify all D3D12_BARRIER_ACCESS bits under ALL_COMMANDS_BIT.
        let all_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_COMMON, all_stage, None, true),
            VK_ACCESS_2_MEMORY_WRITE_BIT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_COMMON,
                all_stage,
                Some(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
                false,
            ),
            VK_ACCESS_2_MEMORY_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_COMMON,
                all_stage,
                Some(D3D12_BARRIER_LAYOUT_COMMON),
                false,
            ),
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_CONSTANT_BUFFER, all_stage, None, false),
            VK_ACCESS_2_UNIFORM_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                all_stage,
                None,
                true,
            ),
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
                all_stage,
                None,
                false
            ),
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_COPY_SOURCE, all_stage, None, false),
            VK_ACCESS_2_TRANSFER_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_RESOLVE_SOURCE, all_stage, None, false),
            VK_ACCESS_2_TRANSFER_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_RESOLVE_DEST, all_stage, None, true),
            VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_STREAM_OUTPUT, all_stage, None, true),
            VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
                all_stage,
                None,
                false,
            ),
            VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                None,
                false,
            ),
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_PREDICATION,
                VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
                None,
                false,
            ),
            VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_PREDICATION,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                    | VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
                None,
                false,
            ),
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ,
                all_stage,
                None,
                false
            ),
            VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE,
                all_stage,
                None,
                true
            ),
            VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ,
                all_stage,
                None,
                false
            ),
            VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR
        );
        assert_eq!(
            translate_barrier_access(
                D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE,
                all_stage,
                None,
                true
            ),
            VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR
        );
        assert_eq!(
            translate_barrier_access(D3D12_BARRIER_ACCESS_GLOBAL, all_stage, None, true),
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT
        );

        // NO_ACCESS combined with another bit is sanitized to NONE and counted in diagnostics.
        let mut diag = TranslationDiagnostics::default();
        let gb = translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS
                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            },
            BarrierQueueKind::Direct,
            &caps,
            Some(&mut diag),
        );
        assert_eq!(gb.src_access_mask, VK_ACCESS_2_NONE);
        assert!(gb
            .dst_access_mask
            .contains(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
        assert!(gb.dst_access_mask.contains(VK_ACCESS_2_TRANSFER_WRITE_BIT));
        assert_eq!(diag.sanitized_no_access_conflicts, 1);
    }

    #[test]
    fn split_conflict_cross_ecl_and_coalescer_hazard_edges() {
        let mut translator = EnhancedBarrierTranslator::default();
        let tex = TextureBarrierResourceInfo {
            vk_image: 0x7777,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: true,
            tracked_layout: Some(VkImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        };

        // Cross-command-list split End without an earlier Begin in this translator keeps layout
        // stable and clears src_access_mask.
        let cross_ecl_end = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_SPLIT,
            sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
            access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            resource: tex,
            subresources: D3d12BarrierSubresourceRange::all(),
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert_eq!(cross_ecl_end.image_barriers.len(), 1);
        assert_eq!(
            cross_ecl_end.image_barriers[0].src_stage_mask,
            VK_PIPELINE_STAGE_2_NONE
        );
        assert_eq!(
            cross_ecl_end.image_barriers[0].src_access_mask,
            VK_ACCESS_2_NONE
        );
        assert_eq!(
            cross_ecl_end.image_barriers[0].old_layout,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            cross_ecl_end.image_barriers[0].new_layout,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );

        // Intervening non-split barrier on a resource with a pending Begin flushes the pending Begin.
        let conflict_batch = translator.translate_descs(&[
            EnhancedBarrierDesc::Texture {
                sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                sync_after: D3D12_BARRIER_SYNC_SPLIT,
                access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                access_after: D3D12_BARRIER_ACCESS_COMMON,
                layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                layout_after: D3D12_BARRIER_LAYOUT_PRESENT,
                resource: tex,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            EnhancedBarrierDesc::Texture {
                sync_before: D3D12_BARRIER_SYNC_NONE,
                sync_after: D3D12_BARRIER_SYNC_NONE,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_COMMON,
                layout_after: D3D12_BARRIER_LAYOUT_PRESENT,
                resource: tex,
                subresources: D3d12BarrierSubresourceRange::all(),
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        ]);
        assert_eq!(translator.diagnostics.split_conflicts_flushed, 1);
        assert_eq!(conflict_batch.image_barriers.len(), 2);
        assert_eq!(
            conflict_batch.image_barriers[0].new_layout,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        );
        assert_eq!(
            conflict_batch.image_barriers[0].dst_access_mask,
            VK_ACCESS_2_NONE
        );

        // Convert to crate::render_graph structs cleanly.
        let rg_img: crate::render_graph::VkImageMemoryBarrier2 =
            conflict_batch.image_barriers[0].into();
        assert_eq!(rg_img.new_layout, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR.0);
        let bb = translate_buffer_barrier(
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            0x8888,
            0,
            0,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        );
        assert_eq!(bb.size, VK_WHOLE_SIZE);
        let rg_buf: crate::render_graph::VkBufferMemoryBarrier2 = bb.into();
        assert_eq!(rg_buf.buffer, 0x8888);

        // Coalescer must preserve WAR, WAW, layout changes (even read-to-read), and non-adjacent globals.
        let war_buf = TranslatedBarrier::Buffer(translate_buffer_barrier(
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            0x4444,
            0,
            512,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        ));
        let layout_change_rar = translate_texture_barrier(
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            TextureBarrierResourceInfo {
                vk_image: 0x5555,
                is_swapchain: false,
                ..Default::default()
            },
            D3d12BarrierSubresourceRange::all(),
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        );
        let empty_stage_buf = TranslatedBarrier::Buffer(translate_buffer_barrier(
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_SYNC_VERTEX_SHADING,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
            0x6666,
            0,
            256,
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        ));
        let g_before = TranslatedBarrier::Memory(translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            },
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        ));
        let g_after = TranslatedBarrier::Memory(translate_global_barrier(
            &D3d12GlobalBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            },
            BarrierQueueKind::Direct,
            &Sync2DeviceCaps::default(),
            None,
        ));

        let (kept, stats) = coalesce_barriers_with_stats(&[
            g_before,
            war_buf,
            empty_stage_buf,
            layout_change_rar,
            g_after,
        ]);
        assert_eq!(stats.dropped_empty_stage, 1);
        assert_eq!(stats.merged_global_barriers, 0);
        assert_eq!(kept.len(), 4);
    }

    #[test]
    fn split_barrier_begin_end_preserves_producer_access_with_no_access_and_intervening_work() {
        let mut translator = EnhancedBarrierTranslator::default();
        let rt_tex = TextureBarrierResourceInfo {
            vk_image: 0x6202,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: Some(VkImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        };
        let other_tex = TextureBarrierResourceInfo {
            vk_image: 0x9999,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: Some(VkImageLayout::UNDEFINED),
        };
        let subres = D3d12BarrierSubresourceRange::range(0, 1, 0, 1, 0, 1);

        // Spec-compliant split Begin: SyncAfter = SPLIT, AccessAfter = NO_ACCESS.
        let begin_batch = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
            sync_after: D3D12_BARRIER_SYNC_SPLIT,
            access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
            layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            resource: rt_tex,
            subresources: subres,
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert!(begin_batch.is_empty());
        assert_eq!(translator.pending_split_count(), 1);

        // Intervening unrelated texture barrier between Begin and End.
        let mid_batch = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_NONE,
            sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED,
            layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            resource: other_tex,
            subresources: subres,
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert_eq!(mid_batch.image_barriers.len(), 1);
        assert_eq!(translator.pending_split_count(), 1);

        // Spec-compliant split End: SyncBefore = SPLIT, AccessBefore = NO_ACCESS.
        let mut end_batch = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_SPLIT,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            resource: rt_tex,
            subresources: subres,
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert_eq!(translator.pending_split_count(), 0);
        assert_eq!(translator.diagnostics.paired_split_barriers, 1);
        end_batch.coalesce();
        assert_eq!(end_batch.image_barriers.len(), 1);
        let ib = end_batch.image_barriers[0];
        assert_eq!(ib.old_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(ib.new_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        assert_eq!(
            ib.src_stage_mask,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
        );
        assert_eq!(
            ib.src_access_mask,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
        );
        assert_eq!(ib.dst_stage_mask, VK_PIPELINE_STAGE_2_COPY_BIT);
        assert_eq!(ib.dst_access_mask, VK_ACCESS_2_TRANSFER_READ_BIT);

        // Buffer split Begin + End with NO_ACCESS and COMMON consumer access.
        let buf_res = BufferBarrierResourceInfo { vk_buffer: 0x6203 };
        let b_begin = translator.translate_descs(&[EnhancedBarrierDesc::Buffer {
            sync_before: D3D12_BARRIER_SYNC_COPY,
            sync_after: D3D12_BARRIER_SYNC_SPLIT,
            access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
            access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
            resource: buf_res,
            offset: 0,
            size: 1024,
        }]);
        assert!(b_begin.is_empty());
        let mut b_end = translator.translate_descs(&[EnhancedBarrierDesc::Buffer {
            sync_before: D3D12_BARRIER_SYNC_SPLIT,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_COMMON,
            resource: buf_res,
            offset: 0,
            size: 1024,
        }]);
        b_end.coalesce();
        assert_eq!(b_end.buffer_barriers.len(), 1);
        let bb = b_end.buffer_barriers[0];
        assert_eq!(bb.src_stage_mask, VK_PIPELINE_STAGE_2_COPY_BIT);
        assert_eq!(bb.src_access_mask, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        assert_eq!(bb.dst_stage_mask, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        assert_eq!(
            bb.dst_access_mask,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT
        );

        // Unmatched split Begin with write access must survive coalesce() as an availability flush.
        let _ = translator.translate_descs(&[EnhancedBarrierDesc::Buffer {
            sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            sync_after: D3D12_BARRIER_SYNC_SPLIT,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
            resource: BufferBarrierResourceInfo { vk_buffer: 0x6204 },
            offset: 0,
            size: 512,
        }]);
        let mut flushed = translator.flush_pending_splits();
        flushed.coalesce();
        assert_eq!(flushed.buffer_barriers.len(), 1);
        assert_eq!(
            flushed.buffer_barriers[0].src_stage_mask,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        );
        assert!(flushed.buffer_barriers[0]
            .src_access_mask
            .contains(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
        assert_eq!(
            flushed.buffer_barriers[0].dst_stage_mask,
            VK_PIPELINE_STAGE_2_NONE
        );
    }

    #[test]
    fn vk14_abi_audit_extended_write_bits() {
        // Entry #316: VK_ACCESS_2_OPTICAL_FLOW_WRITE_BIT_NV is 0x0800_0000_0000 (bit 43),
        // not 0x0080_0000_0000 (bit 39, unassigned).
        assert!(VkAccessFlags2(0x0800_0000_0000).has_write());
        assert!(!VkAccessFlags2(0x0080_0000_0000).has_write());
        assert!(VkAccessFlags2(0x2000_0000_0000).has_write());
        assert!(VkAccessFlags2(0x0001_0000_0000_0000).has_write());
        assert!(VkAccessFlags2(0x0010_0000_0000_0000).has_write());
        assert!(VkAccessFlags2(0x0100_0000_0000_0000).has_write());
        assert!(!VK_ACCESS_2_SHADER_SAMPLED_READ_BIT.has_write());
        assert!(!VK_ACCESS_2_SHADER_STORAGE_READ_BIT.has_write());
        assert!(!VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT.has_write());
    }
}
