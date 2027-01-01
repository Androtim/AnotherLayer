//! Built-from-scratch, sandboxed Direct2D (`d2d1.dll`) COM implementation
//! (`ID2D1Factory`, `ID2D1Resource`, `ID2D1Brush`, `ID2D1SolidColorBrush`,
//! `ID2D1GradientStopCollection`, `ID2D1LinearGradientBrush`,
//! `ID2D1RadialGradientBrush`, `ID2D1StrokeStyle`,
//! `ID2D1DrawingStateBlock`, `ID2D1Bitmap`, `ID2D1Geometry` and subclasses,
//! `ID2D1GeometrySink`, `ID2D1RenderTarget`, `ID2D1BitmapRenderTarget`,
//! `ID2D1HwndRenderTarget`, `ID2D1DCRenderTarget`) with a pure-Rust CPU
//! BGRA8/RGBA8 software 2D rasterizer.
//!
//! Written from public Microsoft `d2d1.h` / `d2d1_1.h` specifications using
//! Rust `std` only and zero external crates.

use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::wic_com::{
    GUID_WIC_PIXEL_FORMAT_32BPP_BGRA, GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
    GUID_WIC_PIXEL_FORMAT_32BPP_RGBA,
};
use crate::win64_os_ext::read_guid_unaligned;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const D2D1_COM_MAGIC: u64 = 0x414C_4432_4431_434D;
const MIN_VALID_GUEST_PTR: usize = 0x10000;

/// Maximum accepted render target or bitmap width/height in pixels.
pub const D2D1_MAX_SURFACE_DIM: u32 = 16_384;
/// Maximum accepted pixel buffer allocation size in bytes (64 MiB).
pub const D2D1_MAX_SURFACE_BYTES: usize = 64 * 1024 * 1024;
/// Default Direct2D logical DPI.
pub const D2D1_DEFAULT_DPI: f32 = 96.0;
pub const D2D1_DRAW_TEXT_OPTIONS_CLIP: u32 = 0x0000_0002;
const D2D1_MAX_GLYPHS_PER_RUN: usize = 4096;
const D2D1_MAX_TEXT_LEN: usize = 65_536;
const D2D1_MAX_GEOMETRY_DEPTH: usize = 32;
const D2D1_MAX_GEOMETRY_FIGURES: usize = 4096;
const D2D1_MAX_GEOMETRY_NODES: usize = 16_384;
const D2D1_MAX_PATH_POINTS: usize = 65_536;
const D2D1_MAX_CLIP_DEPTH: usize = 64;
const D2D1_MAX_HWND_FRAMES: usize = 64;
const D2D1_MAX_LAYER_DEPTH: usize = 32;
const D2D1_MAX_LAYER_DIM: u32 = 4096;
const D2D1_MAX_LAYER_BYTES: usize = 64 * 1024 * 1024;

pub const D2D1_ANTIALIAS_MODE_PER_PRIMITIVE: u32 = 0;
pub const D2D1_ANTIALIAS_MODE_ALIASED: u32 = 1;

pub const D2D1_LAYER_OPTIONS_NONE: u32 = 0;
pub const D2D1_LAYER_OPTIONS_INITIALIZE_FOR_CLEARTYPE: u32 = 1;

pub const D2D1_OPACITY_MASK_CONTENT_GRAPHICS: u32 = 0;
pub const D2D1_OPACITY_MASK_CONTENT_TEXT_NATURAL: u32 = 1;
pub const D2D1_OPACITY_MASK_CONTENT_TEXT_GDI_COMPATIBLE: u32 = 2;

// ---- HRESULT / DXGI / Direct2D Constants (`d2d1.h` / `d2derror.h`) ----

pub const D2DERR_UNSUPPORTED_PIXEL_FORMAT: i32 = 0x8898_2F80u32 as i32;
pub const D2DERR_INVALID_CALL: i32 = 0x8899_000Au32 as i32;
pub const D2DERR_WRONG_STATE: i32 = 0x8899_0001u32 as i32;

pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;

pub const D2D1_ALPHA_MODE_UNKNOWN: u32 = 0;
pub const D2D1_ALPHA_MODE_PREMULTIPLIED: u32 = 1;
pub const D2D1_ALPHA_MODE_STRAIGHT: u32 = 2;
pub const D2D1_ALPHA_MODE_IGNORE: u32 = 3;

pub const D2D1_FACTORY_TYPE_SINGLE_THREADED: u32 = 0;
pub const D2D1_FACTORY_TYPE_MULTI_THREADED: u32 = 1;

pub const D2D1_FILL_MODE_ALTERNATE: u32 = 0;
pub const D2D1_FILL_MODE_WINDING: u32 = 1;

pub const D2D1_FIGURE_BEGIN_FILLED: u32 = 0;
pub const D2D1_FIGURE_BEGIN_HOLLOW: u32 = 1;
pub const D2D1_FIGURE_END_OPEN: u32 = 0;
pub const D2D1_FIGURE_END_CLOSED: u32 = 1;

pub const D2D1_EXTEND_MODE_CLAMP: u32 = 0;
pub const D2D1_EXTEND_MODE_WRAP: u32 = 1;
pub const D2D1_EXTEND_MODE_MIRROR: u32 = 2;

pub const D2D1_GAMMA_2_2: u32 = 0;
pub const D2D1_GAMMA_1_0: u32 = 1;

pub const D2D1_WINDOW_STATE_NONE: u32 = 0;

pub const D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR: u32 = 0;
pub const D2D1_BITMAP_INTERPOLATION_MODE_LINEAR: u32 = 1;

pub const D2D1_CAP_STYLE_FLAT: u32 = 0;
pub const D2D1_CAP_STYLE_SQUARE: u32 = 1;
pub const D2D1_CAP_STYLE_ROUND: u32 = 2;
pub const D2D1_CAP_STYLE_TRIANGLE: u32 = 3;

pub const D2D1_LINE_JOIN_MITER: u32 = 0;
pub const D2D1_LINE_JOIN_BEVEL: u32 = 1;
pub const D2D1_LINE_JOIN_ROUND: u32 = 2;
pub const D2D1_LINE_JOIN_MITER_OR_BEVEL: u32 = 3;

pub const D2D1_DASH_STYLE_SOLID: u32 = 0;
pub const D2D1_DASH_STYLE_DASH: u32 = 1;
pub const D2D1_DASH_STYLE_DOT: u32 = 2;
pub const D2D1_DASH_STYLE_DASH_DOT: u32 = 3;
pub const D2D1_DASH_STYLE_DASH_DOT_DOT: u32 = 4;
pub const D2D1_DASH_STYLE_CUSTOM: u32 = 5;

const D2D1_MAX_DASH_SEGMENTS: usize = 16_384;

pub const D2D1_SWEEP_DIRECTION_COUNTER_CLOCKWISE: u32 = 0;
pub const D2D1_ARC_SIZE_LARGE: u32 = 1;

pub const D2D1_COMBINE_MODE_UNION: u32 = 0;
pub const D2D1_COMBINE_MODE_INTERSECT: u32 = 1;
pub const D2D1_COMBINE_MODE_XOR: u32 = 2;
pub const D2D1_COMBINE_MODE_EXCLUDE: u32 = 3;

const WIC_BITMAP_LOCK_WRITE: u32 = 2;

/// `GUID_WICPixelFormat32bppPRGBA` (`3cc4a650-a527-4d37-a916-3142c7ebedba`).
const GUID_WIC_PIXEL_FORMAT_32BPP_PRGBA: Guid = Guid::new(
    0x3cc4_a650,
    0xa527,
    0x4d37,
    [0xa9, 0x16, 0x31, 0x42, 0xc7, 0xeb, 0xed, 0xba],
);

// ---- Direct2D Interface GUIDs (`d2d1.h` / `d2d1_1.h`) ----

/// `IID_ID2D1Factory` (`06152247-6f50-465a-9245-118bfd3b6007`).
pub const IID_ID2D1_FACTORY: Guid = Guid::new(
    0x0615_2247,
    0x6f50,
    0x465a,
    [0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07],
);
/// `IID_ID2D1Factory1` (`bb12d362-daee-4b9a-aa1d-14ba401cfa1f`).
pub const IID_ID2D1_FACTORY1: Guid = Guid::new(
    0xbb12_d362,
    0xdaee,
    0x4b9a,
    [0xaa, 0x1d, 0x14, 0xba, 0x40, 0x1c, 0xfa, 0x1f],
);
/// `IID_ID2D1Resource` (`2cd90691-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_RESOURCE: Guid = Guid::new(
    0x2cd9_0691,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1Image` (`65019f75-8da2-497c-b32c-dfa34e48ede6`).
pub const IID_ID2D1_IMAGE: Guid = Guid::new(
    0x6501_9f75,
    0x8da2,
    0x497c,
    [0xb3, 0x2c, 0xdf, 0xa3, 0x4e, 0x48, 0xed, 0xe6],
);
/// `IID_ID2D1Layer` (`2cd9069b-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_LAYER: Guid = Guid::new(
    0x2cd9_069b,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1Bitmap` (`a2296057-ea42-4099-983b-539fb6505426`).
pub const IID_ID2D1_BITMAP: Guid = Guid::new(
    0xa229_6057,
    0xea42,
    0x4099,
    [0x98, 0x3b, 0x53, 0x9f, 0xb6, 0x50, 0x54, 0x26],
);
/// `IID_ID2D1Brush` (`2cd906a8-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_BRUSH: Guid = Guid::new(
    0x2cd9_06a8,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1SolidColorBrush` (`2cd906a9-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_SOLID_COLOR_BRUSH: Guid = Guid::new(
    0x2cd9_06a9,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1BitmapBrush` (`2cd906aa-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_BITMAP_BRUSH: Guid = Guid::new(
    0x2cd9_06aa,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1GradientStopCollection` (`2cd906a7-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_GRADIENT_STOP_COLLECTION: Guid = Guid::new(
    0x2cd9_06a7,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1LinearGradientBrush` (`2cd906ab-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_LINEAR_GRADIENT_BRUSH: Guid = Guid::new(
    0x2cd9_06ab,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1RadialGradientBrush` (`2cd906ac-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_RADIAL_GRADIENT_BRUSH: Guid = Guid::new(
    0x2cd9_06ac,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1StrokeStyle` (`2cd9069d-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_STROKE_STYLE: Guid = Guid::new(
    0x2cd9_069d,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1DrawingStateBlock` (`28506e39-ebf6-46a1-bb47-fd85565ab957`).
pub const IID_ID2D1_DRAWING_STATE_BLOCK: Guid = Guid::new(
    0x2850_6e39,
    0xebf6,
    0x46a1,
    [0xbb, 0x47, 0xfd, 0x85, 0x56, 0x5a, 0xb9, 0x57],
);
/// `IID_ID2D1Geometry` (`2cd906a1-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_GEOMETRY: Guid = Guid::new(
    0x2cd9_06a1,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1RectangleGeometry` (`2cd906a2-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_RECTANGLE_GEOMETRY: Guid = Guid::new(
    0x2cd9_06a2,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1RoundedRectangleGeometry` (`2cd906a3-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_ROUNDED_RECTANGLE_GEOMETRY: Guid = Guid::new(
    0x2cd9_06a3,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1EllipseGeometry` (`2cd906a4-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_ELLIPSE_GEOMETRY: Guid = Guid::new(
    0x2cd9_06a4,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1GeometryGroup` (`2cd906a6-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_GEOMETRY_GROUP: Guid = Guid::new(
    0x2cd9_06a6,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1TransformedGeometry` (`2cd906bb-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_TRANSFORMED_GEOMETRY: Guid = Guid::new(
    0x2cd9_06bb,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1PathGeometry` (`2cd906a5-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_PATH_GEOMETRY: Guid = Guid::new(
    0x2cd9_06a5,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1SimplifiedGeometrySink` (`2cd9069e-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_SIMPLIFIED_GEOMETRY_SINK: Guid = Guid::new(
    0x2cd9_069e,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1GeometrySink` (`2cd9069f-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_GEOMETRY_SINK: Guid = Guid::new(
    0x2cd9_069f,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1RenderTarget` (`2cd90694-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_RENDER_TARGET: Guid = Guid::new(
    0x2cd9_0694,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1BitmapRenderTarget` (`2cd90695-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_BITMAP_RENDER_TARGET: Guid = Guid::new(
    0x2cd9_0695,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1HwndRenderTarget` (`2cd90698-12e2-11dc-9fed-001143a055f9`).
pub const IID_ID2D1_HWND_RENDER_TARGET: Guid = Guid::new(
    0x2cd9_0698,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
/// `IID_ID2D1DCRenderTarget` (`1c51bc64-de61-46fd-9899-63a5d8f03950`).
pub const IID_ID2D1_DC_RENDER_TARGET: Guid = Guid::new(
    0x1c51_bc64,
    0xde61,
    0x46fd,
    [0x98, 0x99, 0x63, 0xa5, 0xd8, 0xf0, 0x39, 0x50],
);

// ---- ABI Structs (`d2d1.h`) ----

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1Point2F {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct D2d1Point2U {
    pub x: u32,
    pub y: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1SizeF {
    pub width: f32,
    pub height: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct D2d1SizeU {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1RectF {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct D2d1RectU {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct D2d1RectI {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1ColorF {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct D2d1PixelFormat {
    pub format: u32,
    pub alpha_mode: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct D2d1Matrix3x2F {
    pub m11: f32,
    pub m12: f32,
    pub m21: f32,
    pub m22: f32,
    pub dx: f32,
    pub dy: f32,
}

impl Default for D2d1Matrix3x2F {
    fn default() -> Self {
        Self::identity()
    }
}

impl D2d1Matrix3x2F {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 0.0,
            dy: 0.0,
        }
    }

    #[must_use]
    pub fn rotation(angle_deg: f32, center: D2d1Point2F) -> Self {
        let rad = angle_deg.to_radians();
        let (sin, cos) = rad.sin_cos();
        Self {
            m11: cos,
            m12: sin,
            m21: -sin,
            m22: cos,
            dx: center.x - center.x * cos + center.y * sin,
            dy: center.y - center.x * sin - center.y * cos,
        }
    }

    #[must_use]
    pub fn skew(angle_x_deg: f32, angle_y_deg: f32, center: D2d1Point2F) -> Self {
        let tx = angle_x_deg.to_radians().tan();
        let ty = angle_y_deg.to_radians().tan();
        Self {
            m11: 1.0,
            m12: ty,
            m21: tx,
            m22: 1.0,
            dx: -center.y * tx,
            dy: -center.x * ty,
        }
    }

    #[must_use]
    pub fn determinant(&self) -> f32 {
        self.m11 * self.m22 - self.m12 * self.m21
    }

    #[must_use]
    pub fn is_invertible(&self) -> bool {
        self.invert().is_some()
    }

    #[must_use]
    pub fn invert(&self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let out = Self {
            m11: self.m22 * inv,
            m12: -self.m12 * inv,
            m21: -self.m21 * inv,
            m22: self.m11 * inv,
            dx: (self.m21 * self.dy - self.m22 * self.dx) * inv,
            dy: (self.m12 * self.dx - self.m11 * self.dy) * inv,
        };
        if out.m11.is_finite()
            && out.m12.is_finite()
            && out.m21.is_finite()
            && out.m22.is_finite()
            && out.dx.is_finite()
            && out.dy.is_finite()
        {
            Some(out)
        } else {
            None
        }
    }

    #[must_use]
    pub fn multiply(&self, rhs: &Self) -> Self {
        Self {
            m11: self.m11 * rhs.m11 + self.m12 * rhs.m21,
            m12: self.m11 * rhs.m12 + self.m12 * rhs.m22,
            m21: self.m21 * rhs.m11 + self.m22 * rhs.m21,
            m22: self.m21 * rhs.m12 + self.m22 * rhs.m22,
            dx: self.dx * rhs.m11 + self.dy * rhs.m21 + rhs.dx,
            dy: self.dx * rhs.m12 + self.dy * rhs.m22 + rhs.dy,
        }
    }

    #[must_use]
    pub fn transform_point(&self, p: D2d1Point2F) -> D2d1Point2F {
        D2d1Point2F {
            x: p.x * self.m11 + p.y * self.m21 + self.dx,
            y: p.x * self.m12 + p.y * self.m22 + self.dy,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1RoundedRect {
    pub rect: D2d1RectF,
    pub radius_x: f32,
    pub radius_y: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1Ellipse {
    pub point: D2d1Point2F,
    pub radius_x: f32,
    pub radius_y: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1GradientStop {
    pub position: f32,
    pub color: D2d1ColorF,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1BrushProperties {
    pub opacity: f32,
    pub transform: D2d1Matrix3x2F,
}

impl Default for D2d1BrushProperties {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            transform: D2d1Matrix3x2F::identity(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1LinearGradientBrushProperties {
    pub start_point: D2d1Point2F,
    pub end_point: D2d1Point2F,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct D2d1RadialGradientBrushProperties {
    pub center: D2d1Point2F,
    pub gradient_origin_offset: D2d1Point2F,
    pub radius_x: f32,
    pub radius_y: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1BitmapBrushProperties {
    pub extend_mode_x: u32,
    pub extend_mode_y: u32,
    pub interpolation_mode: u32,
}

impl Default for D2d1BitmapBrushProperties {
    fn default() -> Self {
        Self {
            extend_mode_x: D2D1_EXTEND_MODE_CLAMP,
            extend_mode_y: D2D1_EXTEND_MODE_CLAMP,
            interpolation_mode: D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1BitmapProperties {
    pub pixel_format: D2d1PixelFormat,
    pub dpi_x: f32,
    pub dpi_y: f32,
}

impl Default for D2d1BitmapProperties {
    fn default() -> Self {
        Self {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: D2D1_DEFAULT_DPI,
            dpi_y: D2D1_DEFAULT_DPI,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1RenderTargetProperties {
    pub rt_type: u32,
    pub pixel_format: D2d1PixelFormat,
    pub dpi_x: f32,
    pub dpi_y: f32,
    pub usage: u32,
    pub min_level: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1HwndRenderTargetProperties {
    pub hwnd: *mut c_void,
    pub pixel_size: D2d1SizeU,
    pub present_options: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1StrokeStyleProperties {
    pub start_cap: u32,
    pub end_cap: u32,
    pub dash_cap: u32,
    pub line_join: u32,
    pub miter_limit: f32,
    pub dash_style: u32,
    pub dash_offset: f32,
}

impl Default for D2d1StrokeStyleProperties {
    fn default() -> Self {
        Self {
            start_cap: 0,
            end_cap: 0,
            dash_cap: 0,
            line_join: 0,
            miter_limit: 10.0,
            dash_style: 0,
            dash_offset: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1DrawingStateDescription {
    pub antialias_mode: u32,
    pub text_antialias_mode: u32,
    pub tag1: u64,
    pub tag2: u64,
    pub transform: D2d1Matrix3x2F,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1BezierSegment {
    pub point1: D2d1Point2F,
    pub point2: D2d1Point2F,
    pub point3: D2d1Point2F,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1QuadraticBezierSegment {
    pub point1: D2d1Point2F,
    pub point2: D2d1Point2F,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct D2d1ArcSegment {
    pub point: D2d1Point2F,
    pub size: D2d1SizeF,
    pub rotation_angle: f32,
    pub sweep_direction: u32,
    pub arc_size: u32,
}

// ---- Pointer & Format Helpers ----

#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_guest_range(addr: usize, len: usize) -> bool {
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
        && addr
            .checked_add(len)
            .is_some_and(|end| end <= MAX_VALID_GUEST_PTR)
}

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

fn resolve_pixel_format(
    requested: D2d1PixelFormat,
    fallback: D2d1PixelFormat,
) -> Option<D2d1PixelFormat> {
    let format = match requested.format {
        DXGI_FORMAT_UNKNOWN => fallback.format,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM => requested.format,
        _ => return None,
    };
    let alpha_mode = match requested.alpha_mode {
        D2D1_ALPHA_MODE_UNKNOWN => fallback.alpha_mode,
        D2D1_ALPHA_MODE_PREMULTIPLIED | D2D1_ALPHA_MODE_STRAIGHT | D2D1_ALPHA_MODE_IGNORE => {
            requested.alpha_mode
        }
        _ => return None,
    };
    Some(D2d1PixelFormat { format, alpha_mode })
}

fn resolve_dpi(dpi_x: f32, dpi_y: f32, fallback_x: f32, fallback_y: f32) -> (f32, f32) {
    let x = if dpi_x.is_finite() && dpi_x > 0.0 {
        dpi_x
    } else {
        fallback_x
    };
    let y = if dpi_y.is_finite() && dpi_y > 0.0 {
        dpi_y
    } else {
        fallback_y
    };
    (x, y)
}

fn checked_surface_len(width: u32, height: u32) -> Option<usize> {
    if width == 0 || height == 0 || width > D2D1_MAX_SURFACE_DIM || height > D2D1_MAX_SURFACE_DIM {
        return None;
    }
    let len = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    (len <= D2D1_MAX_SURFACE_BYTES).then_some(len)
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn u8_to_f32(v: u8) -> f32 {
    (v as f32) / 255.0
}

// ---- CPU Pixel Surface & Blending ----

/// `D2D1_LAYER_PARAMETERS` (`d2d1.h`, 72 bytes on Win64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct D2d1LayerParameters {
    pub content_bounds: D2d1RectF,
    pub geometric_mask: *mut c_void,
    pub mask_antialias_mode: u32,
    pub mask_transform: D2d1Matrix3x2F,
    pub opacity: f32,
    pub opacity_brush: *mut c_void,
    pub layer_options: u32,
}

impl Default for D2d1LayerParameters {
    fn default() -> Self {
        Self {
            content_bounds: D2d1RectF {
                left: f32::NEG_INFINITY,
                top: f32::NEG_INFINITY,
                right: f32::INFINITY,
                bottom: f32::INFINITY,
            },
            geometric_mask: ptr::null_mut(),
            mask_antialias_mode: D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
            mask_transform: D2d1Matrix3x2F::identity(),
            opacity: 1.0,
            opacity_brush: ptr::null_mut(),
            layer_options: D2D1_LAYER_OPTIONS_NONE,
        }
    }
}

#[derive(Debug, Clone)]
struct PixelSurface {
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    format: D2d1PixelFormat,
    dpi_x: f32,
    dpi_y: f32,
    pixels: Vec<u8>,
}

impl PixelSurface {
    fn new(
        width: u32,
        height: u32,
        format: D2d1PixelFormat,
        dpi_x: f32,
        dpi_y: f32,
    ) -> Option<Self> {
        Self::new_at_origin(0, 0, width, height, format, dpi_x, dpi_y)
    }

    fn new_at_origin(
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        format: D2d1PixelFormat,
        dpi_x: f32,
        dpi_y: f32,
    ) -> Option<Self> {
        let len = checked_surface_len(width, height)?;
        Some(Self {
            origin_x,
            origin_y,
            width,
            height,
            format,
            dpi_x,
            dpi_y,
            pixels: vec![0u8; len],
        })
    }

    fn stride(&self) -> usize {
        (self.width as usize) * 4
    }

    fn read_pixel_premul(&self, x: u32, y: u32) -> [f32; 4] {
        let Some(lx) = x.checked_sub(self.origin_x) else {
            return [0.0; 4];
        };
        let Some(ly) = y.checked_sub(self.origin_y) else {
            return [0.0; 4];
        };
        if lx >= self.width || ly >= self.height {
            return [0.0; 4];
        }
        let idx = ((ly as usize) * (self.width as usize) + (lx as usize)) * 4;
        let p = &self.pixels[idx..idx + 4];
        let (r, g, b, a) = if self.format.format == DXGI_FORMAT_R8G8B8A8_UNORM {
            (
                u8_to_f32(p[0]),
                u8_to_f32(p[1]),
                u8_to_f32(p[2]),
                u8_to_f32(p[3]),
            )
        } else {
            (
                u8_to_f32(p[2]),
                u8_to_f32(p[1]),
                u8_to_f32(p[0]),
                u8_to_f32(p[3]),
            )
        };
        match self.format.alpha_mode {
            D2D1_ALPHA_MODE_PREMULTIPLIED => [r, g, b, a],
            D2D1_ALPHA_MODE_STRAIGHT => [r * a, g * a, b * a, a],
            _ => [r, g, b, 1.0],
        }
    }

    fn write_pixel_premul(&mut self, x: u32, y: u32, pr: f32, pg: f32, pb: f32, a: f32) {
        let Some(lx) = x.checked_sub(self.origin_x) else {
            return;
        };
        let Some(ly) = y.checked_sub(self.origin_y) else {
            return;
        };
        if lx >= self.width || ly >= self.height {
            return;
        }
        let idx = ((ly as usize) * (self.width as usize) + (lx as usize)) * 4;
        let a_clamped = a.clamp(0.0, 1.0);
        let (r, g, b, out_a) = match self.format.alpha_mode {
            D2D1_ALPHA_MODE_PREMULTIPLIED => (pr, pg, pb, a_clamped),
            D2D1_ALPHA_MODE_STRAIGHT => {
                if a_clamped > 1e-6 {
                    (pr / a_clamped, pg / a_clamped, pb / a_clamped, a_clamped)
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                }
            }
            _ => (pr, pg, pb, 1.0),
        };
        let dst = &mut self.pixels[idx..idx + 4];
        if self.format.format == DXGI_FORMAT_R8G8B8A8_UNORM {
            dst[0] = f32_to_u8(r);
            dst[1] = f32_to_u8(g);
            dst[2] = f32_to_u8(b);
            dst[3] = f32_to_u8(out_a);
        } else {
            dst[0] = f32_to_u8(b);
            dst[1] = f32_to_u8(g);
            dst[2] = f32_to_u8(r);
            dst[3] = f32_to_u8(out_a);
        }
    }

    fn blend_pixel_premul(&mut self, x: u32, y: u32, spr: f32, spg: f32, spb: f32, sa: f32) {
        if !sa.is_finite() || !spr.is_finite() || !spg.is_finite() || !spb.is_finite() {
            return;
        }
        let sa = sa.clamp(0.0, 1.0);
        if sa <= 0.0 {
            return;
        }
        let [dpr, dpg, dpb, da] = self.read_pixel_premul(x, y);
        let inv = 1.0 - sa;
        self.write_pixel_premul(
            x,
            y,
            spr + dpr * inv,
            spg + dpg * inv,
            spb + dpb * inv,
            sa + da * inv,
        );
    }

    #[inline]
    fn blend_pixel_premul_cov(&mut self, x: u32, y: u32, premul: [f32; 4], cov: f32) {
        if !cov.is_finite() {
            return;
        }
        let c = cov.clamp(0.0, 1.0);
        if c <= 0.0 {
            return;
        }
        self.blend_pixel_premul(
            x,
            y,
            premul[0] * c,
            premul[1] * c,
            premul[2] * c,
            premul[3] * c,
        );
    }

    fn clear_region(&mut self, clip: (u32, u32, u32, u32), color: D2d1ColorF) {
        let a = color.a.clamp(0.0, 1.0);
        let pr = color.r.clamp(0.0, 1.0) * a;
        let pg = color.g.clamp(0.0, 1.0) * a;
        let pb = color.b.clamp(0.0, 1.0) * a;
        for y in clip.1..clip.3 {
            for x in clip.0..clip.2 {
                self.write_pixel_premul(x, y, pr, pg, pb, a);
            }
        }
    }

    #[inline]
    fn wrap_coord_i(idx: i64, size: u32, mode: u32) -> u32 {
        let s = size as i64;
        if s <= 1 {
            return 0;
        }
        match mode {
            D2D1_EXTEND_MODE_WRAP => idx.rem_euclid(s) as u32,
            D2D1_EXTEND_MODE_MIRROR => {
                let m = idx.rem_euclid(2 * s);
                (if m >= s { 2 * s - 1 - m } else { m }) as u32
            }
            _ => idx.clamp(0, s - 1) as u32,
        }
    }

    fn sample_premul_nearest(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_premul_nearest_extend(u, v, D2D1_EXTEND_MODE_CLAMP, D2D1_EXTEND_MODE_CLAMP)
    }

    fn sample_premul_nearest_extend(
        &self,
        u: f32,
        v: f32,
        extend_x: u32,
        extend_y: u32,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || !u.is_finite() || !v.is_finite() {
            return [0.0; 4];
        }
        let x = Self::wrap_coord_i(u.floor() as i64, self.width, extend_x);
        let y = Self::wrap_coord_i(v.floor() as i64, self.height, extend_y);
        self.read_pixel_premul(x, y)
    }

    fn sample_premul_linear(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_premul_linear_extend(u, v, D2D1_EXTEND_MODE_CLAMP, D2D1_EXTEND_MODE_CLAMP)
    }

    fn sample_premul_linear_extend(
        &self,
        u: f32,
        v: f32,
        extend_x: u32,
        extend_y: u32,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || !u.is_finite() || !v.is_finite() {
            return [0.0; 4];
        }
        let (x0, x1, tx) = Self::linear_axis(u, self.width, extend_x);
        let (y0, y1, ty) = Self::linear_axis(v, self.height, extend_y);
        let c00 = self.read_pixel_premul(x0, y0);
        let c10 = self.read_pixel_premul(x1, y0);
        let c01 = self.read_pixel_premul(x0, y1);
        let c11 = self.read_pixel_premul(x1, y1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] * (1.0 - tx) + c10[i] * tx;
            let bot = c01[i] * (1.0 - tx) + c11[i] * tx;
            out[i] = top * (1.0 - ty) + bot * ty;
        }
        out
    }

    #[inline]
    fn linear_axis(coord: f32, size: u32, mode: u32) -> (u32, u32, f32) {
        if size <= 1 {
            return (0, 0, 0.0);
        }
        let fx = if matches!(mode, D2D1_EXTEND_MODE_WRAP | D2D1_EXTEND_MODE_MIRROR) {
            let period = if mode == D2D1_EXTEND_MODE_MIRROR {
                f64::from(size) * 2.0
            } else {
                f64::from(size)
            };
            ((f64::from(coord) - 0.5).rem_euclid(period)) as f32
        } else {
            (coord - 0.5).clamp(0.0, (size - 1) as f32)
        };
        let fl = fx.floor();
        let i0 = fl as i64;
        let t = (fx - fl).clamp(0.0, 1.0);
        let p0 = Self::wrap_coord_i(i0, size, mode);
        let p1 = Self::wrap_coord_i(i0.saturating_add(1), size, mode);
        (p0, p1, t)
    }

    fn copy_from_memory(
        &mut self,
        dst_rect: Option<D2d1RectU>,
        src_data: *const u8,
        pitch: u32,
    ) -> i32 {
        if !is_valid_ptr(src_data) {
            return E_POINTER;
        }
        let rect = dst_rect.unwrap_or(D2d1RectU {
            left: 0,
            top: 0,
            right: self.width,
            bottom: self.height,
        });
        if rect.left >= rect.right
            || rect.top >= rect.bottom
            || rect.right > self.width
            || rect.bottom > self.height
        {
            return E_INVALIDARG;
        }
        let copy_w = (rect.right - rect.left) as usize;
        let row_bytes = copy_w * 4;
        if (pitch as usize) < row_bytes {
            return E_INVALIDARG;
        }
        let dst_stride = self.stride();
        let rows = (rect.bottom - rect.top) as usize;
        let Some(total_span) = (rows - 1)
            .checked_mul(pitch as usize)
            .and_then(|v| v.checked_add(row_bytes))
        else {
            return E_INVALIDARG;
        };
        if !is_valid_guest_range(src_data as usize, total_span) {
            return E_INVALIDARG;
        }
        for row in 0..rows {
            let Some(src_off) = row.checked_mul(pitch as usize) else {
                return E_INVALIDARG;
            };
            let dst_off = ((rect.top as usize) + row) * dst_stride + (rect.left as usize) * 4;
            unsafe {
                ptr::copy_nonoverlapping(
                    src_data.add(src_off),
                    self.pixels.as_mut_ptr().add(dst_off),
                    row_bytes,
                );
            }
        }
        S_OK
    }

    fn copy_from_surface(
        &mut self,
        dst_point: D2d1Point2U,
        src: &PixelSurface,
        src_rect: Option<D2d1RectU>,
    ) -> i32 {
        let srect = src_rect.unwrap_or(D2d1RectU {
            left: 0,
            top: 0,
            right: src.width,
            bottom: src.height,
        });
        if srect.left >= srect.right
            || srect.top >= srect.bottom
            || srect.right > src.width
            || srect.bottom > src.height
        {
            return E_INVALIDARG;
        }
        let copy_w = srect.right - srect.left;
        let copy_h = srect.bottom - srect.top;
        if dst_point.x.saturating_add(copy_w) > self.width
            || dst_point.y.saturating_add(copy_h) > self.height
        {
            return E_INVALIDARG;
        }
        for row in 0..copy_h {
            for col in 0..copy_w {
                let [pr, pg, pb, a] = src.read_pixel_premul(srect.left + col, srect.top + row);
                self.write_pixel_premul(dst_point.x + col, dst_point.y + row, pr, pg, pb, a);
            }
        }
        S_OK
    }
}

// ---- Geometry Flattening & Math ----

#[derive(Debug, Clone)]
struct PathFigure {
    points: Vec<D2d1Point2F>,
    closed: bool,
    filled: bool,
}

#[derive(Debug, Clone)]
struct PathGeometryState {
    fill_mode: u32,
    segment_count: u32,
    figures: Vec<PathFigure>,
    active_figure: Option<PathFigure>,
    sink_open: bool,
}

impl Default for PathGeometryState {
    fn default() -> Self {
        Self {
            fill_mode: D2D1_FILL_MODE_ALTERNATE,
            segment_count: 0,
            figures: Vec::new(),
            active_figure: None,
            sink_open: false,
        }
    }
}

#[derive(Debug, Clone)]
enum GeometryKind {
    Rectangle(D2d1RectF),
    RoundedRectangle(D2d1RoundedRect),
    Ellipse(D2d1Ellipse),
    Group {
        fill_mode: u32,
        sources: Vec<Arc<GeometryData>>,
    },
    Transformed {
        source: Arc<GeometryData>,
        transform: D2d1Matrix3x2F,
    },
    Path(Arc<Mutex<PathGeometryState>>),
}

#[derive(Debug)]
struct GeometryData {
    factory: Arc<D2d1FactoryState>,
    depth: usize,
    kind: GeometryKind,
}

fn flatten_cubic(
    p0: D2d1Point2F,
    p1: D2d1Point2F,
    p2: D2d1Point2F,
    p3: D2d1Point2F,
    out: &mut Vec<D2d1Point2F>,
) {
    if !p0.x.is_finite()
        || !p0.y.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !p2.x.is_finite()
        || !p2.y.is_finite()
        || !p3.x.is_finite()
        || !p3.y.is_finite()
    {
        return;
    }
    const STEPS: usize = 16;
    for i in 1..=STEPS {
        if out.len() >= D2D1_MAX_PATH_POINTS {
            break;
        }
        let t = i as f32 / STEPS as f32;
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let x = mt2 * mt * p0.x + 3.0 * mt2 * t * p1.x + 3.0 * mt * t2 * p2.x + t2 * t * p3.x;
        let y = mt2 * mt * p0.y + 3.0 * mt2 * t * p1.y + 3.0 * mt * t2 * p2.y + t2 * t * p3.y;
        if x.is_finite() && y.is_finite() {
            out.push(D2d1Point2F { x, y });
        }
    }
}

fn flatten_quadratic(
    p0: D2d1Point2F,
    p1: D2d1Point2F,
    p2: D2d1Point2F,
    out: &mut Vec<D2d1Point2F>,
) {
    if !p0.x.is_finite()
        || !p0.y.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !p2.x.is_finite()
        || !p2.y.is_finite()
    {
        return;
    }
    const STEPS: usize = 12;
    for i in 1..=STEPS {
        if out.len() >= D2D1_MAX_PATH_POINTS {
            break;
        }
        let t = i as f32 / STEPS as f32;
        let mt = 1.0 - t;
        let x = mt * mt * p0.x + 2.0 * mt * t * p1.x + t * t * p2.x;
        let y = mt * mt * p0.y + 2.0 * mt * t * p1.y + t * t * p2.y;
        if x.is_finite() && y.is_finite() {
            out.push(D2d1Point2F { x, y });
        }
    }
}

fn flatten_arc(p0: D2d1Point2F, arc: &D2d1ArcSegment, out: &mut Vec<D2d1Point2F>) {
    let mut rx = arc.size.width.abs();
    let mut ry = arc.size.height.abs();
    let p1 = arc.point;
    if !p0.x.is_finite()
        || !p0.y.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !arc.rotation_angle.is_finite()
    {
        return;
    }
    if (p0.x - p1.x).abs() < 1e-6 && (p0.y - p1.y).abs() < 1e-6 {
        return;
    }
    if rx < 1e-6 || ry < 1e-6 {
        out.push(p1);
        return;
    }
    let phi = arc.rotation_angle.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dx2 = (p0.x - p1.x) * 0.5;
    let dy2 = (p0.y - p1.y) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;
    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-12);
    let f_large = arc.arc_size == D2D1_ARC_SIZE_LARGE;
    let f_sweep = arc.sweep_direction != D2D1_SWEEP_DIRECTION_COUNTER_CLOCKWISE;
    let sign = if f_large == f_sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);
    let cx = cos_phi * cxp - sin_phi * cyp + (p0.x + p1.x) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (p0.y + p1.y) * 0.5;
    let theta1 = ((y1p - cyp) / ry).atan2((x1p - cxp) / rx);
    let mut dtheta = ((-y1p - cyp) / ry).atan2((-x1p - cxp) / rx) - theta1;
    let two_pi = std::f32::consts::TAU;
    if !f_sweep && dtheta > 0.0 {
        dtheta -= two_pi;
    } else if f_sweep && dtheta < 0.0 {
        dtheta += two_pi;
    }
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !theta1.is_finite()
        || !dtheta.is_finite()
    {
        return;
    }
    const STEPS: usize = 24;
    for i in 1..=STEPS {
        if out.len() >= D2D1_MAX_PATH_POINTS {
            break;
        }
        let t = i as f32 / STEPS as f32;
        let ang = theta1 + dtheta * t;
        let (sa, ca) = ang.sin_cos();
        let lx = rx * ca;
        let ly = ry * sa;
        out.push(D2d1Point2F {
            x: cos_phi * lx - sin_phi * ly + cx,
            y: sin_phi * lx + cos_phi * ly + cy,
        });
    }
}

fn flatten_geometry(geo: &GeometryData, transform: &D2d1Matrix3x2F) -> (u32, Vec<PathFigure>) {
    let mut figs = Vec::new();
    let mut node_budget = D2D1_MAX_GEOMETRY_NODES;
    let mode = flatten_geometry_inner(geo, transform, 0, &mut node_budget, &mut figs);
    (mode, figs)
}

fn flatten_geometry_inner(
    geo: &GeometryData,
    transform: &D2d1Matrix3x2F,
    depth: usize,
    node_budget: &mut usize,
    figs_out: &mut Vec<PathFigure>,
) -> u32 {
    if depth >= D2D1_MAX_GEOMETRY_DEPTH
        || figs_out.len() >= D2D1_MAX_GEOMETRY_FIGURES
        || *node_budget == 0
    {
        return D2D1_FILL_MODE_ALTERNATE;
    }
    *node_budget -= 1;
    match &geo.kind {
        GeometryKind::Rectangle(r) => {
            let pts = [
                D2d1Point2F {
                    x: r.left,
                    y: r.top,
                },
                D2d1Point2F {
                    x: r.right,
                    y: r.top,
                },
                D2d1Point2F {
                    x: r.right,
                    y: r.bottom,
                },
                D2d1Point2F {
                    x: r.left,
                    y: r.bottom,
                },
            ]
            .into_iter()
            .map(|p| transform.transform_point(p))
            .collect();
            figs_out.push(PathFigure {
                points: pts,
                closed: true,
                filled: true,
            });
            D2D1_FILL_MODE_WINDING
        }
        GeometryKind::RoundedRectangle(rr) => {
            let r = rr.rect;
            let hw = ((r.right - r.left) * 0.5).max(0.0);
            let hh = ((r.bottom - r.top) * 0.5).max(0.0);
            let rx = rr.radius_x.abs().min(hw);
            let ry = rr.radius_y.abs().min(hh);
            let mut pts = Vec::with_capacity(32);
            let corners = [
                (r.right - rx, r.top + ry, -std::f32::consts::FRAC_PI_2),
                (r.right - rx, r.bottom - ry, 0.0),
                (r.left + rx, r.bottom - ry, std::f32::consts::FRAC_PI_2),
                (r.left + rx, r.top + ry, std::f32::consts::PI),
            ];
            for (cx, cy, start) in corners {
                for i in 0..=6 {
                    let a = start + (i as f32 / 6.0) * std::f32::consts::FRAC_PI_2;
                    let (sa, ca) = a.sin_cos();
                    pts.push(transform.transform_point(D2d1Point2F {
                        x: cx + rx * ca,
                        y: cy + ry * sa,
                    }));
                }
            }
            figs_out.push(PathFigure {
                points: pts,
                closed: true,
                filled: true,
            });
            D2D1_FILL_MODE_WINDING
        }
        GeometryKind::Ellipse(e) => {
            const SEGMENTS: usize = 48;
            let mut pts = Vec::with_capacity(SEGMENTS);
            for i in 0..SEGMENTS {
                let a = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
                let (sa, ca) = a.sin_cos();
                pts.push(transform.transform_point(D2d1Point2F {
                    x: e.point.x + e.radius_x * ca,
                    y: e.point.y + e.radius_y * sa,
                }));
            }
            figs_out.push(PathFigure {
                points: pts,
                closed: true,
                filled: true,
            });
            D2D1_FILL_MODE_WINDING
        }
        GeometryKind::Group { fill_mode, sources } => {
            for s in sources {
                if figs_out.len() >= D2D1_MAX_GEOMETRY_FIGURES || *node_budget == 0 {
                    break;
                }
                let _ = flatten_geometry_inner(s, transform, depth + 1, node_budget, figs_out);
            }
            *fill_mode
        }
        GeometryKind::Transformed {
            source,
            transform: inner,
        } => {
            let combined = inner.multiply(transform);
            flatten_geometry_inner(source, &combined, depth + 1, node_budget, figs_out)
        }
        GeometryKind::Path(path) => {
            let guard = path
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let remain = D2D1_MAX_GEOMETRY_FIGURES.saturating_sub(figs_out.len());
            for f in guard.figures.iter().take(remain) {
                figs_out.push(PathFigure {
                    points: f
                        .points
                        .iter()
                        .copied()
                        .map(|p| transform.transform_point(p))
                        .collect(),
                    closed: f.closed,
                    filled: f.filled,
                });
            }
            guard.fill_mode
        }
    }
}

fn figures_bounds(figures: &[PathFigure]) -> D2d1RectF {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for fig in figures {
        for p in &fig.points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if min_x.is_finite() {
        D2d1RectF {
            left: min_x,
            top: min_y,
            right: max_x,
            bottom: max_y,
        }
    } else {
        D2d1RectF::default()
    }
}

fn figures_area(figures: &[PathFigure]) -> f32 {
    let mut total = 0.0f32;
    for fig in figures {
        if !fig.filled || fig.points.len() < 3 {
            continue;
        }
        let mut s = 0.0f32;
        let n = fig.points.len();
        for i in 0..n {
            let a = fig.points[i];
            let b = fig.points[(i + 1) % n];
            s += a.x * b.y - b.x * a.y;
        }
        total += (s * 0.5).abs();
    }
    total
}

fn figures_length(figures: &[PathFigure]) -> f32 {
    let mut total = 0.0f32;
    for fig in figures {
        if fig.points.len() < 2 {
            continue;
        }
        let n = fig.points.len();
        let segs = if fig.closed { n } else { n - 1 };
        for i in 0..segs {
            let a = fig.points[i];
            let b = fig.points[(i + 1) % n];
            total += (b.x - a.x).hypot(b.y - a.y);
        }
    }
    total
}

fn point_in_figures(pt: D2d1Point2F, figures: &[PathFigure], fill_mode: u32) -> bool {
    let mut crossings = 0i32;
    let mut winding = 0i32;
    for fig in figures {
        if !fig.filled || fig.points.len() < 3 {
            continue;
        }
        let n = fig.points.len();
        for i in 0..n {
            let a = fig.points[i];
            let b = fig.points[(i + 1) % n];
            let crosses_y = (a.y <= pt.y && b.y > pt.y) || (b.y <= pt.y && a.y > pt.y);
            if !crosses_y {
                continue;
            }
            let t = (pt.y - a.y) / (b.y - a.y);
            let ix = a.x + t * (b.x - a.x);
            if pt.x < ix {
                crossings += 1;
            }
            let cross = (b.x - a.x) * (pt.y - a.y) - (pt.x - a.x) * (b.y - a.y);
            if a.y <= pt.y && b.y > pt.y && cross > 0.0 {
                winding += 1;
            } else if b.y <= pt.y && a.y > pt.y && cross < 0.0 {
                winding -= 1;
            }
        }
    }
    if fill_mode == D2D1_FILL_MODE_WINDING {
        winding != 0
    } else {
        (crossings & 1) != 0
    }
}

fn dist_to_segment(pt: D2d1Point2F, a: D2d1Point2F, b: D2d1Point2F) -> f32 {
    let vx = b.x - a.x;
    let vy = b.y - a.y;
    let wx = pt.x - a.x;
    let wy = pt.y - a.y;
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-12 {
        return wx.hypot(wy);
    }
    let t = ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0);
    let px = a.x + t * vx;
    let py = a.y + t * vy;
    (pt.x - px).hypot(pt.y - py)
}

fn min_dist_to_stroke(pt: D2d1Point2F, figures: &[PathFigure]) -> f32 {
    let mut best = f32::INFINITY;
    for fig in figures {
        if fig.points.is_empty() {
            continue;
        }
        if fig.points.len() == 1 {
            let p = fig.points[0];
            best = best.min((pt.x - p.x).hypot(pt.y - p.y));
            continue;
        }
        let n = fig.points.len();
        let segs = if fig.closed { n } else { n - 1 };
        for i in 0..segs {
            best = best.min(dist_to_segment(pt, fig.points[i], fig.points[(i + 1) % n]));
        }
    }
    best
}

#[inline]
fn world_per_device_pixel(inv: &D2d1Matrix3x2F) -> f32 {
    let sx = inv.m11.hypot(inv.m12);
    let sy = inv.m21.hypot(inv.m22);
    ((sx + sy) * 0.5).max(1e-4)
}

#[derive(Clone, Copy)]
struct ScanEdge {
    x0: f32,
    y0: f32,
    x1: f32,
    y_lo: f32,
    y_hi: f32,
    dir: i32,
    inv_dy: f32,
}

fn build_scan_edges(figures: &[PathFigure]) -> Vec<ScanEdge> {
    let mut edges = Vec::new();
    let push_edge = |edges: &mut Vec<ScanEdge>, a: D2d1Point2F, b: D2d1Point2F| {
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            return;
        }
        let dy = b.y - a.y;
        if !dy.is_finite() || dy.abs() <= 1e-6 {
            return;
        }
        let inv_dy = 1.0 / dy;
        if !inv_dy.is_finite() {
            return;
        }
        let (y_lo, y_hi, dir) = if dy > 0.0 {
            (a.y, b.y, 1)
        } else {
            (b.y, a.y, -1)
        };
        edges.push(ScanEdge {
            x0: a.x,
            y0: a.y,
            x1: b.x,
            y_lo,
            y_hi,
            dir,
            inv_dy,
        });
    };
    for fig in figures {
        if !fig.filled || fig.points.len() < 3 {
            continue;
        }
        let n = fig.points.len();
        for i in 0..n {
            push_edge(&mut edges, fig.points[i], fig.points[(i + 1) % n]);
        }
    }
    edges
}

#[allow(clippy::too_many_arguments)]
fn rasterize_fill_scanline(
    surf: &mut PixelSurface,
    edges: &[ScanEdge],
    fill_mode: u32,
    clip: (u32, u32, u32, u32),
    inv: &D2d1Matrix3x2F,
    brush: &BrushSnapshot,
    antialiased: bool,
) {
    let (cx0, cy0, cx1, cy1) = clip;
    if edges.is_empty() || cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let w = (cx1 - cx0) as usize;
    let base_x = cx0 as f32;
    let samples: u32 = if antialiased { 4 } else { 1 };
    let inv_samples = 1.0 / ((samples * samples) as f32);
    let mut row_cov = vec![0u16; w];
    let mut crossings: Vec<(f32, i32)> = Vec::with_capacity(edges.len());
    let use_winding = fill_mode == D2D1_FILL_MODE_WINDING;

    for y in cy0..cy1 {
        row_cov.fill(0);
        for sr in 0..samples {
            let sy = y as f32 + (sr as f32 + 0.5) / (samples as f32);
            crossings.clear();
            for e in edges {
                if sy >= e.y_lo && sy < e.y_hi {
                    let t = (sy - e.y0) * e.inv_dy;
                    let ix = e.x0 + (e.x1 - e.x0) * t;
                    crossings.push((ix, e.dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut acc = 0i32;
            let mut inside = false;
            let mut span_start = 0.0f32;
            for &(cx, dir) in &crossings {
                let prev_inside = inside;
                if use_winding {
                    acc += dir;
                    inside = acc != 0;
                } else {
                    acc ^= 1;
                    inside = acc != 0;
                }
                if !prev_inside && inside {
                    span_start = cx;
                } else if prev_inside && !inside {
                    let span_end = cx;
                    if span_start.is_finite() && span_end.is_finite() && span_end > span_start {
                        let sf = samples as f32;
                        let max_sc = (w as isize) * (samples as isize) - 1;
                        let max_scf = max_sc as f32;
                        let lo = ((span_start - base_x) * sf - 0.5)
                            .ceil()
                            .clamp(0.0, max_scf) as isize;
                        let hi =
                            ((span_end - base_x) * sf - 0.5).floor().clamp(0.0, max_scf) as isize;
                        for sc in lo..=hi {
                            let sx = base_x + (sc as f32 + 0.5) / sf;
                            if sx >= span_start && sx < span_end {
                                let px = (sc as usize) / (samples as usize);
                                row_cov[px] = row_cov[px].saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
        for (px, &c) in row_cov.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let x = cx0 + px as u32;
            let cov = (c as f32) * inv_samples;
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
        }
    }
}

fn rasterize_mask_coverage(
    edges: &[ScanEdge],
    fill_mode: u32,
    bounds: (u32, u32, u32, u32),
    antialiased: bool,
) -> Vec<f32> {
    let (cx0, cy0, cx1, cy1) = bounds;
    let w = cx1.saturating_sub(cx0) as usize;
    let h = cy1.saturating_sub(cy0) as usize;
    let total = w.saturating_mul(h);
    if edges.is_empty() || total == 0 {
        return vec![0.0; total];
    }
    let mut out = vec![0.0f32; total];
    let base_x = cx0 as f32;
    let samples: u32 = if antialiased { 4 } else { 1 };
    let inv_samples = 1.0 / ((samples * samples) as f32);
    let mut row_cov = vec![0u16; w];
    let mut crossings: Vec<(f32, i32)> = Vec::with_capacity(edges.len());
    let use_winding = fill_mode == D2D1_FILL_MODE_WINDING;

    for row_idx in 0..h {
        let y = cy0 + row_idx as u32;
        row_cov.fill(0);
        for sr in 0..samples {
            let sy = y as f32 + (sr as f32 + 0.5) / (samples as f32);
            crossings.clear();
            for e in edges {
                if sy >= e.y_lo && sy < e.y_hi {
                    let t = (sy - e.y0) * e.inv_dy;
                    let ix = e.x0 + (e.x1 - e.x0) * t;
                    crossings.push((ix, e.dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut acc = 0i32;
            let mut inside = false;
            let mut span_start = 0.0f32;
            for &(cx, dir) in &crossings {
                let prev_inside = inside;
                if use_winding {
                    acc += dir;
                    inside = acc != 0;
                } else {
                    acc ^= 1;
                    inside = acc != 0;
                }
                if !prev_inside && inside {
                    span_start = cx;
                } else if prev_inside && !inside {
                    let span_end = cx;
                    if span_start.is_finite() && span_end.is_finite() && span_end > span_start {
                        let sf = samples as f32;
                        let max_sc = (w as isize) * (samples as isize) - 1;
                        let max_scf = max_sc as f32;
                        let lo = ((span_start - base_x) * sf - 0.5)
                            .ceil()
                            .clamp(0.0, max_scf) as isize;
                        let hi =
                            ((span_end - base_x) * sf - 0.5).floor().clamp(0.0, max_scf) as isize;
                        for sc in lo..=hi {
                            let sx = base_x + (sc as f32 + 0.5) / sf;
                            if sx >= span_start && sx < span_end {
                                let px = (sc as usize) / (samples as usize);
                                row_cov[px] = row_cov[px].saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
        let row_off = row_idx * w;
        for (px, &c) in row_cov.iter().enumerate() {
            if c > 0 {
                out[row_off + px] = ((c as f32) * inv_samples).clamp(0.0, 1.0);
            }
        }
    }
    out
}

fn ellipse_sdf(pt: D2d1Point2F, e: &D2d1Ellipse) -> f32 {
    let rx = e.radius_x.abs();
    let ry = e.radius_y.abs();
    if rx <= 1e-6 || ry <= 1e-6 {
        return f32::INFINITY;
    }
    let dx = pt.x - e.point.x;
    let dy = pt.y - e.point.y;
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let f = (dx * dx) / rx2 + (dy * dy) / ry2 - 1.0;
    let gx = (2.0 * dx) / rx2;
    let gy = (2.0 * dy) / ry2;
    let gl = gx.hypot(gy);
    if gl <= 1e-6 {
        -rx.min(ry)
    } else {
        f / gl
    }
}

fn rounded_rect_sdf(pt: D2d1Point2F, rr: &D2d1RoundedRect) -> f32 {
    let r = rr.rect;
    let cx = (r.left + r.right) * 0.5;
    let cy = (r.top + r.bottom) * 0.5;
    let hw = ((r.right - r.left) * 0.5).max(0.0);
    let hh = ((r.bottom - r.top) * 0.5).max(0.0);
    let rx = rr.radius_x.abs().min(hw);
    let ry = rr.radius_y.abs().min(hh);
    let px = (pt.x - cx).abs();
    let py = (pt.y - cy).abs();
    if rx <= 1e-6 || ry <= 1e-6 {
        let qx = px - hw;
        let qy = py - hh;
        return qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0);
    }
    let ix = (hw - rx).max(0.0);
    let iy = (hh - ry).max(0.0);
    let dx = px - ix;
    let dy = py - iy;
    if dx > 0.0 && dy > 0.0 {
        let norm = (dx / rx).hypot(dy / ry);
        (norm - 1.0) * rx.min(ry)
    } else {
        (px - hw).max(py - hh)
    }
}

fn ellipse_contains(pt: D2d1Point2F, e: &D2d1Ellipse) -> bool {
    let rx = e.radius_x.abs();
    let ry = e.radius_y.abs();
    if rx <= 1e-6 || ry <= 1e-6 {
        return false;
    }
    let dx = (pt.x - e.point.x) / rx;
    let dy = (pt.y - e.point.y) / ry;
    dx * dx + dy * dy <= 1.0
}

// ---- Brush State & Sampling ----

#[derive(Debug, Clone)]
struct SolidBrushState {
    color: D2d1ColorF,
    opacity: f32,
    transform: D2d1Matrix3x2F,
}

#[derive(Debug, Clone)]
struct GradientStopCollectionState {
    stops: Vec<D2d1GradientStop>,
    gamma: u32,
    extend_mode: u32,
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

impl GradientStopCollectionState {
    fn sample(&self, mut t: f32) -> D2d1ColorF {
        if self.stops.is_empty() {
            return D2d1ColorF::default();
        }
        if !t.is_finite() {
            if t.is_sign_positive()
                && t.is_infinite()
                && self.extend_mode != D2D1_EXTEND_MODE_WRAP
                && self.extend_mode != D2D1_EXTEND_MODE_MIRROR
            {
                return self.stops[self.stops.len() - 1].color;
            }
            return self.stops[0].color;
        }
        t = match self.extend_mode {
            D2D1_EXTEND_MODE_WRAP => t.rem_euclid(1.0),
            D2D1_EXTEND_MODE_MIRROR => {
                let m = t.rem_euclid(2.0);
                if m > 1.0 {
                    2.0 - m
                } else {
                    m
                }
            }
            _ => t.clamp(0.0, 1.0),
        };
        if t <= self.stops[0].position {
            return self.stops[0].color;
        }
        let last = self.stops.len() - 1;
        if t >= self.stops[last].position {
            return self.stops[last].color;
        }
        for i in 0..last {
            let a = &self.stops[i];
            let b = &self.stops[i + 1];
            if t >= a.position && t <= b.position {
                let span = (b.position - a.position).max(1e-6);
                let f = ((t - a.position) / span).clamp(0.0, 1.0);
                if self.gamma == D2D1_GAMMA_1_0 {
                    let r = srgb_to_linear(a.color.r)
                        + (srgb_to_linear(b.color.r) - srgb_to_linear(a.color.r)) * f;
                    let g = srgb_to_linear(a.color.g)
                        + (srgb_to_linear(b.color.g) - srgb_to_linear(a.color.g)) * f;
                    let bl = srgb_to_linear(a.color.b)
                        + (srgb_to_linear(b.color.b) - srgb_to_linear(a.color.b)) * f;
                    return D2d1ColorF {
                        r: linear_to_srgb(r),
                        g: linear_to_srgb(g),
                        b: linear_to_srgb(bl),
                        a: a.color.a + (b.color.a - a.color.a) * f,
                    };
                }
                return D2d1ColorF {
                    r: a.color.r + (b.color.r - a.color.r) * f,
                    g: a.color.g + (b.color.g - a.color.g) * f,
                    b: a.color.b + (b.color.b - a.color.b) * f,
                    a: a.color.a + (b.color.a - a.color.a) * f,
                };
            }
        }
        self.stops[last].color
    }
}

#[derive(Debug, Clone)]
struct LinearGradientBrushState {
    start: D2d1Point2F,
    end: D2d1Point2F,
    opacity: f32,
    transform: D2d1Matrix3x2F,
    stops: Arc<GradientStopCollectionState>,
}

#[derive(Debug, Clone)]
struct RadialGradientBrushState {
    center: D2d1Point2F,
    origin_offset: D2d1Point2F,
    radius_x: f32,
    radius_y: f32,
    opacity: f32,
    transform: D2d1Matrix3x2F,
    stops: Arc<GradientStopCollectionState>,
}

#[derive(Debug)]
struct BitmapBrushState {
    bitmap_obj: *mut c_void,
    surface: Option<Arc<Mutex<PixelSurface>>>,
    extend_mode_x: u32,
    extend_mode_y: u32,
    interpolation_mode: u32,
    opacity: f32,
    transform: D2d1Matrix3x2F,
}

unsafe impl Send for BitmapBrushState {}

#[derive(Debug, Clone)]
enum BrushSnapshot {
    Solid {
        color: D2d1ColorF,
    },
    Linear {
        start: D2d1Point2F,
        end: D2d1Point2F,
        opacity: f32,
        inv_transform: D2d1Matrix3x2F,
        stops: Arc<GradientStopCollectionState>,
    },
    Radial {
        center: D2d1Point2F,
        origin_offset: D2d1Point2F,
        radius_x: f32,
        radius_y: f32,
        opacity: f32,
        inv_transform: D2d1Matrix3x2F,
        stops: Arc<GradientStopCollectionState>,
    },
    Bitmap {
        surface: PixelSurface,
        extend_mode_x: u32,
        extend_mode_y: u32,
        interpolation_mode: u32,
        opacity: f32,
        inv_transform: D2d1Matrix3x2F,
    },
    Empty,
}

impl BrushSnapshot {
    fn sample_world_premul(&self, p: D2d1Point2F) -> [f32; 4] {
        match self {
            BrushSnapshot::Empty => [0.0; 4],
            BrushSnapshot::Bitmap {
                surface,
                extend_mode_x,
                extend_mode_y,
                interpolation_mode,
                opacity,
                inv_transform,
            } => {
                if surface.width == 0 || surface.height == 0 || *opacity <= 0.0 {
                    return [0.0; 4];
                }
                let q = inv_transform.transform_point(p);
                let dpi_x = if surface.dpi_x.is_finite() && surface.dpi_x > 0.0 {
                    surface.dpi_x
                } else {
                    D2D1_DEFAULT_DPI
                };
                let dpi_y = if surface.dpi_y.is_finite() && surface.dpi_y > 0.0 {
                    surface.dpi_y
                } else {
                    D2D1_DEFAULT_DPI
                };
                let u = q.x * (dpi_x / D2D1_DEFAULT_DPI);
                let v = q.y * (dpi_y / D2D1_DEFAULT_DPI);
                let [pr, pg, pb, a] =
                    if *interpolation_mode == D2D1_BITMAP_INTERPOLATION_MODE_LINEAR {
                        surface.sample_premul_linear_extend(u, v, *extend_mode_x, *extend_mode_y)
                    } else {
                        surface.sample_premul_nearest_extend(u, v, *extend_mode_x, *extend_mode_y)
                    };
                let op = opacity.clamp(0.0, 1.0);
                [pr * op, pg * op, pb * op, a * op]
            }
            other => {
                let c = other.sample_world(p);
                let a = c.a.clamp(0.0, 1.0);
                [
                    c.r.clamp(0.0, 1.0) * a,
                    c.g.clamp(0.0, 1.0) * a,
                    c.b.clamp(0.0, 1.0) * a,
                    a,
                ]
            }
        }
    }

    fn sample_world(&self, p: D2d1Point2F) -> D2d1ColorF {
        match self {
            BrushSnapshot::Empty => D2d1ColorF::default(),
            BrushSnapshot::Bitmap { .. } => {
                let [pr, pg, pb, a] = self.sample_world_premul(p);
                if a <= 1e-6 {
                    D2d1ColorF::default()
                } else {
                    D2d1ColorF {
                        r: (pr / a).clamp(0.0, 1.0),
                        g: (pg / a).clamp(0.0, 1.0),
                        b: (pb / a).clamp(0.0, 1.0),
                        a: a.clamp(0.0, 1.0),
                    }
                }
            }
            BrushSnapshot::Solid { color } => *color,
            BrushSnapshot::Linear {
                start,
                end,
                opacity,
                inv_transform,
                stops,
            } => {
                let q = inv_transform.transform_point(p);
                let dx = end.x - start.x;
                let dy = end.y - start.y;
                let len2 = dx * dx + dy * dy;
                let t = if len2 <= 1e-12 {
                    0.0
                } else {
                    ((q.x - start.x) * dx + (q.y - start.y) * dy) / len2
                };
                let mut c = stops.sample(t);
                c.a = (c.a * *opacity).clamp(0.0, 1.0);
                c
            }
            BrushSnapshot::Radial {
                center,
                origin_offset,
                radius_x,
                radius_y,
                opacity,
                inv_transform,
                stops,
            } => {
                let q = inv_transform.transform_point(p);
                let rx = radius_x.abs();
                let ry = radius_y.abs();
                let t = if rx <= 1e-6 || ry <= 1e-6 {
                    1.0
                } else {
                    let ux = (q.x - center.x) / rx;
                    let uy = (q.y - center.y) / ry;
                    let mut ox = origin_offset.x / rx;
                    let mut oy = origin_offset.y / ry;
                    let o_len2 = ox * ox + oy * oy;
                    if o_len2 < 1e-10 {
                        (ux * ux + uy * uy).sqrt()
                    } else {
                        if o_len2 >= 1.0 {
                            let s = 0.999 / o_len2.sqrt();
                            ox *= s;
                            oy *= s;
                        }
                        let dx = ux - ox;
                        let dy = uy - oy;
                        let a = dx * dx + dy * dy;
                        if a <= 1e-12 {
                            0.0
                        } else {
                            let b = ox * dx + oy * dy;
                            let c = ox * ox + oy * oy - 1.0;
                            let disc = (b * b - a * c).max(0.0).sqrt();
                            let s_pos = (-b + disc) / a;
                            if s_pos <= 1e-6 {
                                1.0
                            } else {
                                1.0 / s_pos
                            }
                        }
                    }
                };
                let mut col = stops.sample(t);
                col.a = (col.a * *opacity).clamp(0.0, 1.0);
                col
            }
        }
    }
}

fn snapshot_brush(ptr: *mut c_void) -> Option<BrushSnapshot> {
    let obj = unsafe { valid_d2d1_obj(ptr) }?;
    match &obj.payload {
        D2d1Payload::SolidColorBrush { state, .. } => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut c = g.color;
            let op = if g.opacity.is_finite() {
                g.opacity.clamp(0.0, 1.0)
            } else {
                1.0
            };
            c.a = (c.a * op).clamp(0.0, 1.0);
            Some(BrushSnapshot::Solid { color: c })
        }
        D2d1Payload::LinearGradientBrush { state, .. } => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let inv = g
                .transform
                .invert()
                .unwrap_or_else(D2d1Matrix3x2F::identity);
            let op = if g.opacity.is_finite() {
                g.opacity.clamp(0.0, 1.0)
            } else {
                1.0
            };
            Some(BrushSnapshot::Linear {
                start: g.start,
                end: g.end,
                opacity: op,
                inv_transform: inv,
                stops: Arc::clone(&g.stops),
            })
        }
        D2d1Payload::RadialGradientBrush { state, .. } => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let inv = g
                .transform
                .invert()
                .unwrap_or_else(D2d1Matrix3x2F::identity);
            let op = if g.opacity.is_finite() {
                g.opacity.clamp(0.0, 1.0)
            } else {
                1.0
            };
            Some(BrushSnapshot::Radial {
                center: g.center,
                origin_offset: g.origin_offset,
                radius_x: g.radius_x,
                radius_y: g.radius_y,
                opacity: op,
                inv_transform: inv,
                stops: Arc::clone(&g.stops),
            })
        }
        D2d1Payload::BitmapBrush { state, .. } => {
            let (surf_arc, ex, ey, interp, op, inv) = {
                let g = state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let inv = g
                    .transform
                    .invert()
                    .unwrap_or_else(D2d1Matrix3x2F::identity);
                let op = if g.opacity.is_finite() {
                    g.opacity.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (
                    g.surface.as_ref().map(Arc::clone),
                    g.extend_mode_x,
                    g.extend_mode_y,
                    g.interpolation_mode,
                    op,
                    inv,
                )
            };
            let Some(surf_arc) = surf_arc else {
                return Some(BrushSnapshot::Empty);
            };
            let surface = surf_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            Some(BrushSnapshot::Bitmap {
                surface,
                extend_mode_x: ex,
                extend_mode_y: ey,
                interpolation_mode: interp,
                opacity: op,
                inv_transform: inv,
            })
        }
        _ => None,
    }
}

// ---- Factory, StrokeStyle, DrawingStateBlock, RenderTarget States ----

#[derive(Debug)]
struct D2d1FactoryState {
    factory_type: u32,
}

#[derive(Debug, Clone)]
struct StrokeStyleState {
    props: D2d1StrokeStyleProperties,
    dashes: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DrawingStateBlockState {
    desc: D2d1DrawingStateDescription,
    text_rendering_params: Option<*mut c_void>,
}

unsafe impl Send for DrawingStateBlockState {}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum RenderTargetKind {
    Hwnd,
    Bitmap,
    Wic,
    Dc,
}

#[derive(Debug)]
struct LayerObjectState {
    size: D2d1SizeF,
}

#[derive(Debug)]
struct LayerFrame {
    bounds: (u32, u32, u32, u32),
    surface: Option<Arc<Mutex<PixelSurface>>>,
    opacity: f32,
    geometric_mask: Option<Arc<GeometryData>>,
    mask_to_device: D2d1Matrix3x2F,
    mask_antialiased: bool,
    opacity_brush: Option<BrushSnapshot>,
    inv_world_to_device: D2d1Matrix3x2F,
    saved_clip_len: usize,
    saved_clip_overflow: usize,
}

#[derive(Debug)]
struct RenderTargetState {
    kind: RenderTargetKind,
    hwnd: *mut c_void,
    wic_bitmap: *mut c_void,
    dxgi_target: Option<crate::d3d11_com::DxgiSurfaceTarget>,
    surface: Arc<Mutex<PixelSurface>>,
    transform: D2d1Matrix3x2F,
    antialias_mode: u32,
    text_antialias_mode: u32,
    text_rendering_params: *mut c_void,
    tag1: u64,
    tag2: u64,
    clip_stack: Vec<(u32, u32, u32, u32)>,
    clip_overflow_depth: usize,
    layer_stack: Vec<LayerFrame>,
    layer_overflow_depth: usize,
    in_draw: bool,
}

unsafe impl Send for RenderTargetState {}

impl RenderTargetState {
    fn active_surface(&self) -> Option<Arc<Mutex<PixelSurface>>> {
        if let Some(layer) = self.layer_stack.last() {
            layer.surface.as_ref().map(Arc::clone)
        } else {
            Some(Arc::clone(&self.surface))
        }
    }

    fn surface_size(&self) -> (u32, u32, f32, f32) {
        let s = self
            .surface
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.width, s.height, s.dpi_x, s.dpi_y)
    }

    fn world_to_device(&self) -> D2d1Matrix3x2F {
        let (_, _, dpi_x, dpi_y) = self.surface_size();
        let sx = dpi_x / D2D1_DEFAULT_DPI;
        let sy = dpi_y / D2D1_DEFAULT_DPI;
        let scale = D2d1Matrix3x2F {
            m11: sx,
            m12: 0.0,
            m21: 0.0,
            m22: sy,
            dx: 0.0,
            dy: 0.0,
        };
        self.transform.multiply(&scale)
    }

    fn active_clip(&self) -> (u32, u32, u32, u32) {
        let base = if let Some(layer) = self.layer_stack.last() {
            layer.bounds
        } else {
            let (w, h, _, _) = self.surface_size();
            (0, 0, w, h)
        };
        if let Some(&c) = self.clip_stack.last() {
            let x0 = c.0.max(base.0).min(base.2);
            let y0 = c.1.max(base.1).min(base.3);
            let x1 = c.2.max(x0).min(base.2);
            let y1 = c.3.max(y0).min(base.3);
            (x0, y0, x1, y1)
        } else {
            base
        }
    }

    fn transformed_layer_bounds(&self, rect: &D2d1RectF) -> (u32, u32, u32, u32) {
        let parent = self.active_clip();
        if rect.left.is_nan()
            || rect.top.is_nan()
            || rect.right.is_nan()
            || rect.bottom.is_nan()
            || rect.left >= rect.right
            || rect.top >= rect.bottom
        {
            return (parent.0, parent.1, parent.0, parent.1);
        }
        // Handle Direct2D InfiniteRect (-f32::MAX..f32::MAX or -inf..inf) cleanly.
        let is_infinite = (!rect.left.is_finite() && rect.left < 0.0)
            || (!rect.top.is_finite() && rect.top < 0.0)
            || (!rect.right.is_finite() && rect.right > 0.0)
            || (!rect.bottom.is_finite() && rect.bottom > 0.0)
            || (rect.left <= -1e20
                && rect.right >= 1e20
                && rect.top <= -1e20
                && rect.bottom >= 1e20);
        if is_infinite {
            return parent;
        }
        if !rect.left.is_finite()
            || !rect.top.is_finite()
            || !rect.right.is_finite()
            || !rect.bottom.is_finite()
        {
            return (parent.0, parent.1, parent.0, parent.1);
        }
        let b = self.transformed_clip_bounds(rect);
        let w = b.2.saturating_sub(b.0);
        let h = b.3.saturating_sub(b.1);
        if w > D2D1_MAX_LAYER_DIM || h > D2D1_MAX_LAYER_DIM {
            let cw = w.min(D2D1_MAX_LAYER_DIM);
            let ch = h.min(D2D1_MAX_LAYER_DIM);
            return (b.0, b.1, b.0 + cw, b.1 + ch);
        }
        b
    }

    fn transformed_clip_bounds(&self, rect: &D2d1RectF) -> (u32, u32, u32, u32) {
        let parent = self.active_clip();
        if !rect.left.is_finite()
            || !rect.top.is_finite()
            || !rect.right.is_finite()
            || !rect.bottom.is_finite()
            || rect.left >= rect.right
            || rect.top >= rect.bottom
        {
            return (parent.0, parent.1, parent.0, parent.1);
        }
        let m = self.world_to_device();
        let corners = [
            m.transform_point(D2d1Point2F {
                x: rect.left,
                y: rect.top,
            }),
            m.transform_point(D2d1Point2F {
                x: rect.right,
                y: rect.top,
            }),
            m.transform_point(D2d1Point2F {
                x: rect.right,
                y: rect.bottom,
            }),
            m.transform_point(D2d1Point2F {
                x: rect.left,
                y: rect.bottom,
            }),
        ];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for c in corners {
            if !c.x.is_finite() || !c.y.is_finite() {
                return (parent.0, parent.1, parent.0, parent.1);
            }
            min_x = min_x.min(c.x);
            min_y = min_y.min(c.y);
            max_x = max_x.max(c.x);
            max_y = max_y.max(c.y);
        }
        let x0 = (min_x.floor() as i64).clamp(parent.0 as i64, parent.2 as i64) as u32;
        let y0 = (min_y.floor() as i64).clamp(parent.1 as i64, parent.3 as i64) as u32;
        let x1 = (max_x.ceil() as i64).clamp(parent.0 as i64, parent.2 as i64) as u32;
        let y1 = (max_y.ceil() as i64).clamp(parent.1 as i64, parent.3 as i64) as u32;
        (x0, y0, x1.max(x0), y1.max(y0))
    }

    fn flush_to_wic_if_needed(&self) {
        if self.kind == RenderTargetKind::Hwnd && !self.hwnd.is_null() {
            let surf = self
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if surf.width > 0 && surf.height > 0 && !surf.pixels.is_empty() {
                let is_bgra = surf.format.format != DXGI_FORMAT_R8G8B8A8_UNORM;
                publish_hwnd_frame(
                    self.hwnd as usize as u64,
                    D2d1HwndFrame {
                        width: surf.width,
                        height: surf.height,
                        is_bgra,
                        pixels: surf.pixels.clone(),
                    },
                );
            }
            return;
        }
        if let Some(ref target) = self.dxgi_target {
            let surf = self
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if surf.width > 0 && surf.height > 0 && !surf.pixels.is_empty() {
                let is_bgra = surf.format.format != DXGI_FORMAT_R8G8B8A8_UNORM;
                let _ = target.write_pixels(surf.width, surf.height, is_bgra, &surf.pixels);
            }
            return;
        }
        if self.kind != RenderTargetKind::Wic || !is_valid_mut_ptr(self.wic_bitmap) {
            return;
        }
        let surf = self
            .surface
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        unsafe { write_surface_to_wic_bitmap(self.wic_bitmap, &surf) };
    }
}

/// Latest rendered Direct2D `ID2D1HwndRenderTarget` surface published on `EndDraw`.
#[derive(Clone, Debug)]
pub struct D2d1HwndFrame {
    pub width: u32,
    pub height: u32,
    pub is_bgra: bool,
    pub pixels: Vec<u8>,
}

impl D2d1HwndFrame {
    /// Converts packed BGRA or RGBA pixels into `0x00RR_GGBB` words for Wayland/PNG output.
    #[must_use]
    pub fn to_xrgb(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.pixels.len() / 4);
        for px in self.pixels.chunks_exact(4) {
            let (r, g, b) = if self.is_bgra {
                (px[2], px[1], px[0])
            } else {
                (px[0], px[1], px[2])
            };
            out.push((u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b));
        }
        out
    }
}

fn hwnd_frames() -> &'static Mutex<std::collections::HashMap<u64, D2d1HwndFrame>> {
    static MAP: std::sync::OnceLock<Mutex<std::collections::HashMap<u64, D2d1HwndFrame>>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn last_hwnd_frame_slot() -> &'static Mutex<Option<D2d1HwndFrame>> {
    static SLOT: std::sync::OnceLock<Mutex<Option<D2d1HwndFrame>>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn publish_hwnd_frame(hwnd: u64, frame: D2d1HwndFrame) {
    if hwnd == 0 {
        return;
    }
    let store = crate::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global();
    let is_child = crate::win64_os_ext::gdi_framebuffer::is_child_hwnd(hwnd);
    let xrgb = frame.to_xrgb();
    let composited_hdc = if !is_child {
        store.composite_hwnd_client_frame(hwnd, frame.width, frame.height, &xrgb)
    } else {
        None
    };
    if let Some(hdc) = composited_hdc {
        crate::win64_os_ext::gdi_framebuffer::present_and_capture_hdc(hdc);
    } else {
        #[cfg(target_os = "linux")]
        if !is_child && !crate::win64_os_ext::wgl_wsi_linux::env_prefers_headless() {
            crate::win64_os_ext::wgl_wsi_linux::imp::present_gdi_xrgb(
                hwnd,
                frame.width,
                frame.height,
                &xrgb,
            );
        }
    }
    *last_hwnd_frame_slot()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(frame.clone());
    let mut frames = hwnd_frames()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !frames.contains_key(&hwnd) && frames.len() >= D2D1_MAX_HWND_FRAMES {
        if let Some(evict_key) = frames.keys().next().copied() {
            frames.remove(&evict_key);
        }
    }
    frames.insert(hwnd, frame);
}

/// Returns a snapshot of the most recent Direct2D `ID2D1HwndRenderTarget` frame published by any window.
#[must_use]
pub fn last_hwnd_frame() -> Option<D2d1HwndFrame> {
    last_hwnd_frame_slot()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Returns a snapshot of the most recent Direct2D `ID2D1HwndRenderTarget` frame for `hwnd`.
#[must_use]
pub fn snapshot_hwnd_frame(hwnd: u64) -> Option<D2d1HwndFrame> {
    if hwnd == 0 {
        return None;
    }
    hwnd_frames()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hwnd)
        .cloned()
}

/// Removes any cached Direct2D `ID2D1HwndRenderTarget` frame for a destroyed `hwnd`.
pub fn clear_hwnd_frame(hwnd: u64) {
    if hwnd == 0 {
        return;
    }
    hwnd_frames()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hwnd);
}

// ---- WIC COM Interop Helpers ----

#[cfg(not(target_arch = "x86_64"))]
type ComAddRefFn = unsafe extern "system" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type ComReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type WicGetSizeFn = unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicGetPixelFormatFn = unsafe extern "system" fn(*mut c_void, *mut Guid) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicGetResolutionFn = unsafe extern "system" fn(*mut c_void, *mut f64, *mut f64) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicCopyPixelsFn =
    unsafe extern "system" fn(*mut c_void, *const D2d1RectI, u32, u32, *mut u8) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicLockFn =
    unsafe extern "system" fn(*mut c_void, *const D2d1RectI, u32, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicLockGetStrideFn = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type WicLockGetDataPtrFn = unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut u8) -> i32;

#[cfg(target_arch = "x86_64")]
type WinAddRefFn = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(target_arch = "x86_64")]
type WinReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(target_arch = "x86_64")]
type WinWicGetSizeFn = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicGetPixelFormatFn = unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicGetResolutionFn = unsafe extern "win64" fn(*mut c_void, *mut f64, *mut f64) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicCopyPixelsFn =
    unsafe extern "win64" fn(*mut c_void, *const D2d1RectI, u32, u32, *mut u8) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicLockFn =
    unsafe extern "win64" fn(*mut c_void, *const D2d1RectI, u32, *mut *mut c_void) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicLockGetStrideFn = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
#[cfg(target_arch = "x86_64")]
type WinWicLockGetDataPtrFn = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut *mut u8) -> i32;

unsafe fn wic_vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
    let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
    unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
}

fn wic_guid_to_d2d_format(g: Guid) -> Option<D2d1PixelFormat> {
    if g == GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA {
        Some(D2d1PixelFormat {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        })
    } else if g == GUID_WIC_PIXEL_FORMAT_32BPP_BGRA {
        Some(D2d1PixelFormat {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_STRAIGHT,
        })
    } else if g == GUID_WIC_PIXEL_FORMAT_32BPP_PRGBA {
        Some(D2d1PixelFormat {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        })
    } else if g == GUID_WIC_PIXEL_FORMAT_32BPP_RGBA {
        Some(D2d1PixelFormat {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_STRAIGHT,
        })
    } else {
        None
    }
}

unsafe fn read_surface_from_wic_source(
    wic_src: *mut c_void,
    override_props: Option<D2d1BitmapProperties>,
) -> Result<PixelSurface, i32> {
    if !is_valid_mut_ptr(wic_src) {
        return Err(E_POINTER);
    }
    let mut w = 0u32;
    let mut h = 0u32;
    let mut pf = Guid::new(0, 0, 0, [0; 8]);
    let mut dpi_x = D2D1_DEFAULT_DPI as f64;
    let mut dpi_y = D2D1_DEFAULT_DPI as f64;

    #[cfg(target_arch = "x86_64")]
    let (hr_sz, hr_pf, hr_res) = {
        let get_size: WinWicGetSizeFn = unsafe { wic_vslot(wic_src, 3) };
        let get_pf: WinWicGetPixelFormatFn = unsafe { wic_vslot(wic_src, 4) };
        let get_res: WinWicGetResolutionFn = unsafe { wic_vslot(wic_src, 5) };
        (
            unsafe { get_size(wic_src, &mut w, &mut h) },
            unsafe { get_pf(wic_src, &mut pf) },
            unsafe { get_res(wic_src, &mut dpi_x, &mut dpi_y) },
        )
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (hr_sz, hr_pf, hr_res) = {
        let get_size: WicGetSizeFn = unsafe { wic_vslot(wic_src, 3) };
        let get_pf: WicGetPixelFormatFn = unsafe { wic_vslot(wic_src, 4) };
        let get_res: WicGetResolutionFn = unsafe { wic_vslot(wic_src, 5) };
        (
            unsafe { get_size(wic_src, &mut w, &mut h) },
            unsafe { get_pf(wic_src, &mut pf) },
            unsafe { get_res(wic_src, &mut dpi_x, &mut dpi_y) },
        )
    };
    if hr_sz < 0 {
        return Err(hr_sz);
    }
    if hr_pf < 0 {
        return Err(hr_pf);
    }
    let src_fmt = wic_guid_to_d2d_format(pf).ok_or(D2DERR_UNSUPPORTED_PIXEL_FORMAT)?;
    let (res_x, res_y) = if hr_res >= 0 {
        resolve_dpi(
            dpi_x as f32,
            dpi_y as f32,
            D2D1_DEFAULT_DPI,
            D2D1_DEFAULT_DPI,
        )
    } else {
        (D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI)
    };
    let final_fmt = if let Some(props) = override_props {
        resolve_pixel_format(props.pixel_format, src_fmt).ok_or(D2DERR_UNSUPPORTED_PIXEL_FORMAT)?
    } else {
        src_fmt
    };
    let (fx, fy) = if let Some(props) = override_props {
        resolve_dpi(props.dpi_x, props.dpi_y, res_x, res_y)
    } else {
        (res_x, res_y)
    };
    let mut surf = PixelSurface::new(w, h, final_fmt, fx, fy).ok_or(E_OUTOFMEMORY)?;
    let stride = surf.stride() as u32;
    let buf_len = surf.pixels.len() as u32;
    let hr_cp = {
        #[cfg(target_arch = "x86_64")]
        {
            let copy_pixels: WinWicCopyPixelsFn = unsafe { wic_vslot(wic_src, 7) };
            unsafe {
                copy_pixels(
                    wic_src,
                    ptr::null(),
                    stride,
                    buf_len,
                    surf.pixels.as_mut_ptr(),
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let copy_pixels: WicCopyPixelsFn = unsafe { wic_vslot(wic_src, 7) };
            unsafe {
                copy_pixels(
                    wic_src,
                    ptr::null(),
                    stride,
                    buf_len,
                    surf.pixels.as_mut_ptr(),
                )
            }
        }
    };
    if hr_cp < 0 {
        return Err(hr_cp);
    }
    Ok(surf)
}

unsafe fn write_surface_to_wic_bitmap(wic_bmp: *mut c_void, surf: &PixelSurface) {
    let mut lock: *mut c_void = ptr::null_mut();
    let rc = D2d1RectI {
        left: 0,
        top: 0,
        right: surf.width as i32,
        bottom: surf.height as i32,
    };
    #[cfg(target_arch = "x86_64")]
    let hr = {
        let lock_fn: WinWicLockFn = unsafe { wic_vslot(wic_bmp, 8) };
        unsafe { lock_fn(wic_bmp, &rc, WIC_BITMAP_LOCK_WRITE, &mut lock) }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let hr = {
        let lock_fn: WicLockFn = unsafe { wic_vslot(wic_bmp, 8) };
        unsafe { lock_fn(wic_bmp, &rc, WIC_BITMAP_LOCK_WRITE, &mut lock) }
    };
    if hr < 0 || !is_valid_mut_ptr(lock) {
        return;
    }
    let mut stride = 0u32;
    let mut size = 0u32;
    let mut data: *mut u8 = ptr::null_mut();
    #[cfg(target_arch = "x86_64")]
    let (hr_s, hr_d) = {
        let get_stride: WinWicLockGetStrideFn = unsafe { wic_vslot(lock, 4) };
        let get_data: WinWicLockGetDataPtrFn = unsafe { wic_vslot(lock, 5) };
        (unsafe { get_stride(lock, &mut stride) }, unsafe {
            get_data(lock, &mut size, &mut data)
        })
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (hr_s, hr_d) = {
        let get_stride: WicLockGetStrideFn = unsafe { wic_vslot(lock, 4) };
        let get_data: WicLockGetDataPtrFn = unsafe { wic_vslot(lock, 5) };
        (unsafe { get_stride(lock, &mut stride) }, unsafe {
            get_data(lock, &mut size, &mut data)
        })
    };
    if hr_s >= 0 && hr_d >= 0 && is_valid_mut_ptr(data) {
        let row_bytes = surf.stride();
        let rows = surf.height as usize;
        if (stride as usize) >= row_bytes && (size as usize) >= rows.saturating_mul(stride as usize)
        {
            for r in 0..rows {
                unsafe {
                    ptr::copy_nonoverlapping(
                        surf.pixels.as_ptr().add(r * row_bytes),
                        data.add(r * stride as usize),
                        row_bytes,
                    );
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let rel: WinReleaseFn = unsafe { wic_vslot(lock, 2) };
        unsafe { rel(lock) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let rel: ComReleaseFn = unsafe { wic_vslot(lock, 2) };
        unsafe { rel(lock) };
    }
}

unsafe fn com_add_ref_raw(ptr: *mut c_void) {
    if !is_valid_mut_ptr(ptr) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let add_ref: WinAddRefFn = unsafe { wic_vslot(ptr, 1) };
        unsafe { add_ref(ptr) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let add_ref: ComAddRefFn = unsafe { wic_vslot(ptr, 1) };
        unsafe { add_ref(ptr) };
    }
}

unsafe fn com_release_raw(ptr: *mut c_void) {
    if !is_valid_mut_ptr(ptr) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let release: WinReleaseFn = unsafe { wic_vslot(ptr, 2) };
        unsafe { release(ptr) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let release: ComReleaseFn = unsafe { wic_vslot(ptr, 2) };
        unsafe { release(ptr) };
    }
}

// ---- COM Object Wrapper ----

enum D2d1Payload {
    Factory(Arc<D2d1FactoryState>),
    SolidColorBrush {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<SolidBrushState>>,
    },
    GradientStopCollection {
        factory: Arc<D2d1FactoryState>,
        state: Arc<GradientStopCollectionState>,
    },
    LinearGradientBrush {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<LinearGradientBrushState>>,
    },
    RadialGradientBrush {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<RadialGradientBrushState>>,
    },
    BitmapBrush {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<BitmapBrushState>>,
    },
    StrokeStyle {
        factory: Arc<D2d1FactoryState>,
        state: Arc<StrokeStyleState>,
    },
    DrawingStateBlock {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<DrawingStateBlockState>>,
    },
    Bitmap {
        factory: Arc<D2d1FactoryState>,
        surface: Arc<Mutex<PixelSurface>>,
    },
    Layer {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<LayerObjectState>>,
    },
    Geometry(Arc<GeometryData>),
    GeometrySink {
        path: Arc<Mutex<PathGeometryState>>,
    },
    RenderTarget {
        factory: Arc<D2d1FactoryState>,
        state: Arc<Mutex<RenderTargetState>>,
    },
}

impl Drop for D2d1Payload {
    fn drop(&mut self) {
        if let D2d1Payload::RenderTarget { state, .. } = self {
            let mut g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !g.wic_bitmap.is_null() {
                let bmp = g.wic_bitmap;
                g.wic_bitmap = ptr::null_mut();
                unsafe { com_release_raw(bmp) };
            }
            if !g.text_rendering_params.is_null() {
                let p = g.text_rendering_params;
                g.text_rendering_params = ptr::null_mut();
                unsafe { com_release_raw(p) };
            }
        } else if let D2d1Payload::DrawingStateBlock { state, .. } = self {
            let mut g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(p) = g.text_rendering_params.take() {
                unsafe { com_release_raw(p) };
            }
        } else if let D2d1Payload::BitmapBrush { state, .. } = self {
            let mut g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !g.bitmap_obj.is_null() {
                let bmp = g.bitmap_obj;
                g.bitmap_obj = ptr::null_mut();
                unsafe { com_release_raw(bmp) };
            }
        }
    }
}

/// Binary Win64 COM object wrapper for Direct2D interfaces (`lpVtbl` at offset 0).
#[repr(C)]
pub struct D2d1ComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: D2d1Payload,
}

fn factory_of(payload: &D2d1Payload) -> Option<Arc<D2d1FactoryState>> {
    match payload {
        D2d1Payload::Factory(f) => Some(Arc::clone(f)),
        D2d1Payload::SolidColorBrush { factory, .. }
        | D2d1Payload::GradientStopCollection { factory, .. }
        | D2d1Payload::LinearGradientBrush { factory, .. }
        | D2d1Payload::RadialGradientBrush { factory, .. }
        | D2d1Payload::BitmapBrush { factory, .. }
        | D2d1Payload::StrokeStyle { factory, .. }
        | D2d1Payload::DrawingStateBlock { factory, .. }
        | D2d1Payload::Bitmap { factory, .. }
        | D2d1Payload::Layer { factory, .. }
        | D2d1Payload::RenderTarget { factory, .. } => Some(Arc::clone(factory)),
        D2d1Payload::Geometry(g) => Some(Arc::clone(&g.factory)),
        D2d1Payload::GeometrySink { .. } => None,
    }
}

fn vtable_for(payload: &D2d1Payload) -> *const *const c_void {
    match payload {
        D2d1Payload::Factory(_) => factory_vtable(),
        D2d1Payload::SolidColorBrush { .. } => solid_brush_vtable(),
        D2d1Payload::GradientStopCollection { .. } => gradient_stop_collection_vtable(),
        D2d1Payload::LinearGradientBrush { .. } => linear_gradient_brush_vtable(),
        D2d1Payload::RadialGradientBrush { .. } => radial_gradient_brush_vtable(),
        D2d1Payload::BitmapBrush { .. } => bitmap_brush_vtable(),
        D2d1Payload::StrokeStyle { .. } => stroke_style_vtable(),
        D2d1Payload::DrawingStateBlock { .. } => drawing_state_block_vtable(),
        D2d1Payload::Bitmap { .. } => bitmap_vtable(),
        D2d1Payload::Layer { .. } => layer_vtable(),
        D2d1Payload::Geometry(g) => match g.kind {
            GeometryKind::Rectangle(_) => rect_geometry_vtable(),
            GeometryKind::RoundedRectangle(_) => rounded_rect_geometry_vtable(),
            GeometryKind::Ellipse(_) => ellipse_geometry_vtable(),
            GeometryKind::Group { .. } => geometry_group_vtable(),
            GeometryKind::Transformed { .. } => transformed_geometry_vtable(),
            GeometryKind::Path(_) => path_geometry_vtable(),
        },
        D2d1Payload::GeometrySink { .. } => geometry_sink_vtable(),
        D2d1Payload::RenderTarget { state, .. } => {
            let kind = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .kind;
            match kind {
                RenderTargetKind::Hwnd => hwnd_render_target_vtable(),
                RenderTargetKind::Bitmap => bitmap_render_target_vtable(),
                RenderTargetKind::Wic => render_target_vtable(),
                RenderTargetKind::Dc => dc_render_target_vtable(),
            }
        }
    }
}

fn live_d2d1_objects() -> &'static Mutex<std::collections::HashSet<usize>> {
    static REGISTRY: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

/// Returns the number of live `D2d1ComObject` allocations currently tracked.
#[must_use]
pub fn live_d2d1_com_object_count() -> usize {
    live_d2d1_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

fn alloc_d2d1_com(payload: D2d1Payload) -> *mut D2d1ComObject {
    let lp_vtbl = vtable_for(&payload);
    let ptr = Box::into_raw(Box::new(D2d1ComObject {
        lp_vtbl,
        magic: D2D1_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
    }));
    live_d2d1_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize);
    ptr
}

unsafe fn valid_d2d1_obj<'a>(ptr: *mut c_void) -> Option<&'a D2d1ComObject> {
    if !is_valid_mut_ptr(ptr) || (ptr as usize) % std::mem::align_of::<D2d1ComObject>() != 0 {
        return None;
    }
    let is_live = live_d2d1_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(ptr as usize));
    if !is_live {
        return None;
    }
    let obj = unsafe { &*ptr.cast::<D2d1ComObject>() };
    (obj.magic == D2D1_COM_MAGIC).then_some(obj)
}

/// Normalizes `(RCX, RDX)` for Win64 COM struct-returning (`sret`) methods so
/// both MSVC C++ `(this, out)` and C-interface / Clang / MinGW `(out, this)`
/// callers work without corrupting the COM object's `lp_vtbl`.
#[inline]
unsafe fn normalize_d2d1_sret_args<T>(arg0: *mut c_void, arg1: *mut T) -> (*mut c_void, *mut T) {
    if unsafe { valid_d2d1_obj(arg0) }.is_none()
        && unsafe { valid_d2d1_obj(arg1.cast::<c_void>()) }.is_some()
    {
        (arg1.cast::<c_void>(), arg0.cast::<T>())
    } else {
        (arg0, arg1)
    }
}

fn supports_iid(payload: &D2d1Payload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        D2d1Payload::Factory(_) => *iid == IID_ID2D1_FACTORY || *iid == IID_ID2D1_FACTORY1,
        D2d1Payload::SolidColorBrush { .. } => {
            *iid == IID_ID2D1_RESOURCE
                || *iid == IID_ID2D1_BRUSH
                || *iid == IID_ID2D1_SOLID_COLOR_BRUSH
        }
        D2d1Payload::GradientStopCollection { .. } => {
            *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_GRADIENT_STOP_COLLECTION
        }
        D2d1Payload::LinearGradientBrush { .. } => {
            *iid == IID_ID2D1_RESOURCE
                || *iid == IID_ID2D1_BRUSH
                || *iid == IID_ID2D1_LINEAR_GRADIENT_BRUSH
        }
        D2d1Payload::RadialGradientBrush { .. } => {
            *iid == IID_ID2D1_RESOURCE
                || *iid == IID_ID2D1_BRUSH
                || *iid == IID_ID2D1_RADIAL_GRADIENT_BRUSH
        }
        D2d1Payload::BitmapBrush { .. } => {
            *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_BRUSH || *iid == IID_ID2D1_BITMAP_BRUSH
        }
        D2d1Payload::StrokeStyle { .. } => {
            *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_STROKE_STYLE
        }
        D2d1Payload::DrawingStateBlock { .. } => {
            *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_DRAWING_STATE_BLOCK
        }
        D2d1Payload::Bitmap { .. } => {
            *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_IMAGE || *iid == IID_ID2D1_BITMAP
        }
        D2d1Payload::Layer { .. } => *iid == IID_ID2D1_RESOURCE || *iid == IID_ID2D1_LAYER,
        D2d1Payload::Geometry(g) => {
            *iid == IID_ID2D1_RESOURCE
                || *iid == IID_ID2D1_GEOMETRY
                || match g.kind {
                    GeometryKind::Rectangle(_) => *iid == IID_ID2D1_RECTANGLE_GEOMETRY,
                    GeometryKind::RoundedRectangle(_) => {
                        *iid == IID_ID2D1_ROUNDED_RECTANGLE_GEOMETRY
                    }
                    GeometryKind::Ellipse(_) => *iid == IID_ID2D1_ELLIPSE_GEOMETRY,
                    GeometryKind::Group { .. } => *iid == IID_ID2D1_GEOMETRY_GROUP,
                    GeometryKind::Transformed { .. } => *iid == IID_ID2D1_TRANSFORMED_GEOMETRY,
                    GeometryKind::Path(_) => *iid == IID_ID2D1_PATH_GEOMETRY,
                }
        }
        D2d1Payload::GeometrySink { .. } => {
            *iid == IID_ID2D1_SIMPLIFIED_GEOMETRY_SINK || *iid == IID_ID2D1_GEOMETRY_SINK
        }
        D2d1Payload::RenderTarget { state, .. } => {
            let kind = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .kind;
            *iid == IID_ID2D1_RESOURCE
                || *iid == IID_ID2D1_RENDER_TARGET
                || match kind {
                    RenderTargetKind::Hwnd => *iid == IID_ID2D1_HWND_RENDER_TARGET,
                    RenderTargetKind::Bitmap => *iid == IID_ID2D1_BITMAP_RENDER_TARGET,
                    RenderTargetKind::Dc => *iid == IID_ID2D1_DC_RENDER_TARGET,
                    RenderTargetKind::Wic => false,
                }
        }
    }
}

/// Test/diagnostic helper to inspect the CPU pixel buffer backing an
/// `ID2D1RenderTarget` created by this module.
///
/// # Safety
/// `rt` must be a valid pointer returned by `CreateHwndRenderTarget`,
/// `CreateWicBitmapRenderTarget`, `CreateDxgiSurfaceRenderTarget`,
/// `CreateDCRenderTarget`, or `CreateCompatibleRenderTarget`.
#[must_use]
pub unsafe fn read_render_target_pixels(
    rt: *mut c_void,
) -> Option<(u32, u32, D2d1PixelFormat, Vec<u8>)> {
    let obj = unsafe { valid_d2d1_obj(rt) }?;
    let D2d1Payload::RenderTarget { state, .. } = &obj.payload else {
        return None;
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let s = g
        .surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some((s.width, s.height, s.format, s.pixels.clone()))
}

// ---- ABI Wrapper Macro ----

macro_rules! d2d1_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
    };
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) {
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) {
            unsafe { $body($($arg),*) }
        }
    };
}

// ---- IUnknown & ID2D1Resource ----

fn saturating_inc_ref(ref_count: &AtomicU32) -> u32 {
    let mut cur = ref_count.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

unsafe fn unk_qi_impl(this: *mut c_void, iid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return E_INVALIDARG;
    };
    let Some(req) = (unsafe { read_guid_unaligned(iid) }) else {
        return E_POINTER;
    };
    if supports_iid(&obj.payload, &req) {
        let _ = saturating_inc_ref(&obj.ref_count);
        unsafe { ptr::write_unaligned(ppv, this) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn unk_add_ref_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return 0;
    };
    saturating_inc_ref(&obj.ref_count)
}

unsafe fn unk_release_impl(this: *mut c_void) -> u32 {
    let next = {
        let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            let next = cur - 1;
            match obj.ref_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => cur = observed,
            }
        }
    };
    if next == 0 {
        let removed = live_d2d1_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(this as usize));
        if removed {
            let mut boxed = unsafe { Box::from_raw(this.cast::<D2d1ComObject>()) };
            boxed.magic = 0;
            drop(boxed);
        }
    }
    next
}

unsafe fn res_get_factory_impl(this: *mut c_void, pp_factory: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_factory) {
        return;
    }
    unsafe { ptr::write_unaligned(pp_factory, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return;
    };
    if let Some(factory) = factory_of(&obj.payload) {
        let f_obj = alloc_d2d1_com(D2d1Payload::Factory(factory));
        unsafe { ptr::write_unaligned(pp_factory, f_obj.cast()) };
    }
}

unsafe fn stub_notimpl_impl(_this: *mut c_void) -> i32 {
    E_NOTIMPL
}

d2d1_com_fn!(unk_qi(this: *mut c_void, iid: *const Guid, ppv: *mut *mut c_void) -> i32 => unk_qi_impl);
d2d1_com_fn!(unk_add_ref(this: *mut c_void) -> u32 => unk_add_ref_impl);
d2d1_com_fn!(unk_release(this: *mut c_void) -> u32 => unk_release_impl);
d2d1_com_fn!(res_get_factory(this: *mut c_void, pp_factory: *mut *mut c_void) => res_get_factory_impl);
d2d1_com_fn!(stub_notimpl(this: *mut c_void) -> i32 => stub_notimpl_impl);

// ---- ID2D1Brush / Solid / Gradient ----

unsafe fn brush_set_opacity_impl(this: *mut c_void, opacity: f32) {
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return;
    };
    match &obj.payload {
        D2d1Payload::SolidColorBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity = opacity;
        }
        D2d1Payload::LinearGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity = opacity;
        }
        D2d1Payload::RadialGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity = opacity;
        }
        D2d1Payload::BitmapBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity = opacity;
        }
        _ => {}
    }
}

unsafe fn brush_set_transform_impl(this: *mut c_void, transform: *const D2d1Matrix3x2F) {
    if !is_valid_ptr(transform) {
        return;
    }
    let m = unsafe { ptr::read_unaligned(transform) };
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return;
    };
    match &obj.payload {
        D2d1Payload::SolidColorBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform = m;
        }
        D2d1Payload::LinearGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform = m;
        }
        D2d1Payload::RadialGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform = m;
        }
        D2d1Payload::BitmapBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform = m;
        }
        _ => {}
    }
}

unsafe fn brush_get_opacity_impl(this: *mut c_void) -> f32 {
    let Some(obj) = (unsafe { valid_d2d1_obj(this) }) else {
        return 1.0;
    };
    match &obj.payload {
        D2d1Payload::SolidColorBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity
        }
        D2d1Payload::LinearGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity
        }
        D2d1Payload::RadialGradientBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity
        }
        D2d1Payload::BitmapBrush { state, .. } => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .opacity
        }
        _ => 1.0,
    }
}

unsafe fn brush_get_transform_impl(this: *mut c_void, out: *mut D2d1Matrix3x2F) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    let m = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::SolidColorBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform
        }
        Some(D2d1Payload::LinearGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform
        }
        Some(D2d1Payload::RadialGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform
        }
        Some(D2d1Payload::BitmapBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform
        }
        _ => D2d1Matrix3x2F::identity(),
    };
    unsafe { ptr::write_unaligned(out, m) };
}

unsafe fn solid_brush_set_color_impl(this: *mut c_void, color: *const D2d1ColorF) {
    if !is_valid_ptr(color) {
        return;
    }
    if let Some(D2d1Payload::SolidColorBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .color = unsafe { ptr::read_unaligned(color) };
    }
}

unsafe fn solid_brush_get_color_impl(this: *mut c_void, out: *mut D2d1ColorF) -> *mut D2d1ColorF {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let c = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::SolidColorBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .color
        }
        _ => D2d1ColorF::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, c) };
    }
    out
}

unsafe fn gsc_get_count_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::GradientStopCollection { state, .. }) => state.stops.len() as u32,
        _ => 0,
    }
}

unsafe fn gsc_get_stops_impl(this: *mut c_void, out: *mut D2d1GradientStop, count: u32) {
    if !is_valid_mut_ptr(out) || count == 0 {
        return;
    }
    if let Some(D2d1Payload::GradientStopCollection { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let n = (count as usize).min(state.stops.len());
        for (i, stop) in state.stops.iter().enumerate().take(n) {
            unsafe { ptr::write_unaligned(out.add(i), *stop) };
        }
    }
}

unsafe fn gsc_get_gamma_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::GradientStopCollection { state, .. }) => state.gamma,
        _ => D2D1_GAMMA_2_2,
    }
}

unsafe fn gsc_get_extend_mode_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::GradientStopCollection { state, .. }) => state.extend_mode,
        _ => D2D1_EXTEND_MODE_CLAMP,
    }
}

unsafe fn lgb_set_start_impl(this: *mut c_void, pt: D2d1Point2F) {
    if let Some(D2d1Payload::LinearGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .start = pt;
    }
}

unsafe fn lgb_set_end_impl(this: *mut c_void, pt: D2d1Point2F) {
    if let Some(D2d1Payload::LinearGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .end = pt;
    }
}

unsafe fn lgb_get_start_impl(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let p = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::LinearGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .start
        }
        _ => D2d1Point2F::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, p) };
    }
    out
}

unsafe fn lgb_get_end_impl(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let p = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::LinearGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .end
        }
        _ => D2d1Point2F::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, p) };
    }
    out
}

unsafe fn lgb_get_stops_impl(this: *mut c_void, pp_stops: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_stops) {
        return;
    }
    unsafe { ptr::write_unaligned(pp_stops, ptr::null_mut()) };
    if let Some(D2d1Payload::LinearGradientBrush { factory, state }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let stops = Arc::clone(
            &state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stops,
        );
        let obj = alloc_d2d1_com(D2d1Payload::GradientStopCollection {
            factory: Arc::clone(factory),
            state: stops,
        });
        unsafe { ptr::write_unaligned(pp_stops, obj.cast()) };
    }
}

d2d1_com_fn!(brush_set_opacity(this: *mut c_void, opacity: f32) => brush_set_opacity_impl);
d2d1_com_fn!(brush_set_transform(this: *mut c_void, transform: *const D2d1Matrix3x2F) => brush_set_transform_impl);
d2d1_com_fn!(brush_get_opacity(this: *mut c_void) -> f32 => brush_get_opacity_impl);
d2d1_com_fn!(brush_get_transform(this: *mut c_void, out: *mut D2d1Matrix3x2F) => brush_get_transform_impl);
d2d1_com_fn!(solid_brush_set_color(this: *mut c_void, color: *const D2d1ColorF) => solid_brush_set_color_impl);
d2d1_com_fn!(solid_brush_get_color(this: *mut c_void, out: *mut D2d1ColorF) -> *mut D2d1ColorF => solid_brush_get_color_impl);
d2d1_com_fn!(gsc_get_count(this: *mut c_void) -> u32 => gsc_get_count_impl);
d2d1_com_fn!(gsc_get_stops(this: *mut c_void, out: *mut D2d1GradientStop, count: u32) => gsc_get_stops_impl);
d2d1_com_fn!(gsc_get_gamma(this: *mut c_void) -> u32 => gsc_get_gamma_impl);
d2d1_com_fn!(gsc_get_extend_mode(this: *mut c_void) -> u32 => gsc_get_extend_mode_impl);
d2d1_com_fn!(lgb_set_start(this: *mut c_void, pt: D2d1Point2F) => lgb_set_start_impl);
d2d1_com_fn!(lgb_set_end(this: *mut c_void, pt: D2d1Point2F) => lgb_set_end_impl);
d2d1_com_fn!(lgb_get_start(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F => lgb_get_start_impl);
d2d1_com_fn!(lgb_get_end(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F => lgb_get_end_impl);
unsafe fn rgb_set_center_impl(this: *mut c_void, pt: D2d1Point2F) {
    if let Some(D2d1Payload::RadialGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .center = pt;
    }
}

unsafe fn rgb_set_origin_offset_impl(this: *mut c_void, pt: D2d1Point2F) {
    if let Some(D2d1Payload::RadialGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .origin_offset = pt;
    }
}

unsafe fn rgb_set_radius_x_impl(this: *mut c_void, rx: f32) {
    if let Some(D2d1Payload::RadialGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .radius_x = rx;
    }
}

unsafe fn rgb_set_radius_y_impl(this: *mut c_void, ry: f32) {
    if let Some(D2d1Payload::RadialGradientBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .radius_y = ry;
    }
}

unsafe fn rgb_get_center_impl(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let p = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::RadialGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .center
        }
        _ => D2d1Point2F::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, p) };
    }
    out
}

unsafe fn rgb_get_origin_offset_impl(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let p = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::RadialGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .origin_offset
        }
        _ => D2d1Point2F::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, p) };
    }
    out
}

unsafe fn rgb_get_radius_x_impl(this: *mut c_void) -> f32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::RadialGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .radius_x
        }
        _ => 0.0,
    }
}

unsafe fn rgb_get_radius_y_impl(this: *mut c_void) -> f32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::RadialGradientBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .radius_y
        }
        _ => 0.0,
    }
}

unsafe fn rgb_get_stops_impl(this: *mut c_void, pp_stops: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_stops) {
        return;
    }
    unsafe { ptr::write_unaligned(pp_stops, ptr::null_mut()) };
    if let Some(D2d1Payload::RadialGradientBrush { factory, state }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let stops = Arc::clone(
            &state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stops,
        );
        let obj = alloc_d2d1_com(D2d1Payload::GradientStopCollection {
            factory: Arc::clone(factory),
            state: stops,
        });
        unsafe { ptr::write_unaligned(pp_stops, obj.cast()) };
    }
}

d2d1_com_fn!(lgb_get_stops(this: *mut c_void, pp_stops: *mut *mut c_void) => lgb_get_stops_impl);
d2d1_com_fn!(rgb_set_center(this: *mut c_void, pt: D2d1Point2F) => rgb_set_center_impl);
d2d1_com_fn!(rgb_set_origin_offset(this: *mut c_void, pt: D2d1Point2F) => rgb_set_origin_offset_impl);
d2d1_com_fn!(rgb_set_radius_x(this: *mut c_void, rx: f32) => rgb_set_radius_x_impl);
d2d1_com_fn!(rgb_set_radius_y(this: *mut c_void, ry: f32) => rgb_set_radius_y_impl);
d2d1_com_fn!(rgb_get_center(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F => rgb_get_center_impl);
d2d1_com_fn!(rgb_get_origin_offset(this: *mut c_void, out: *mut D2d1Point2F) -> *mut D2d1Point2F => rgb_get_origin_offset_impl);
d2d1_com_fn!(rgb_get_radius_x(this: *mut c_void) -> f32 => rgb_get_radius_x_impl);
d2d1_com_fn!(rgb_get_radius_y(this: *mut c_void) -> f32 => rgb_get_radius_y_impl);
d2d1_com_fn!(rgb_get_stops(this: *mut c_void, pp_stops: *mut *mut c_void) => rgb_get_stops_impl);

// ---- ID2D1BitmapBrush ----

unsafe fn bb_set_extend_mode_x_impl(this: *mut c_void, mode: u32) {
    if let Some(D2d1Payload::BitmapBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_mode_x = mode;
    }
}

unsafe fn bb_set_extend_mode_y_impl(this: *mut c_void, mode: u32) {
    if let Some(D2d1Payload::BitmapBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_mode_y = mode;
    }
}

unsafe fn bb_set_interpolation_mode_impl(this: *mut c_void, mode: u32) {
    if let Some(D2d1Payload::BitmapBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .interpolation_mode = mode;
    }
}

unsafe fn bb_set_bitmap_impl(this: *mut c_void, bitmap: *mut c_void) {
    let Some(D2d1Payload::BitmapBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    else {
        return;
    };
    let (new_ptr, new_surf) = if bitmap.is_null() {
        (ptr::null_mut(), None)
    } else {
        let Some(D2d1Payload::Bitmap { surface, .. }) =
            (unsafe { valid_d2d1_obj(bitmap) }).map(|o| &o.payload)
        else {
            return;
        };
        unsafe { com_add_ref_raw(bitmap) };
        (bitmap, Some(Arc::clone(surface)))
    };
    let old_ptr = {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = g.bitmap_obj;
        g.bitmap_obj = new_ptr;
        g.surface = new_surf;
        prev
    };
    if !old_ptr.is_null() {
        unsafe { com_release_raw(old_ptr) };
    }
}

unsafe fn bb_get_extend_mode_x_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::BitmapBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_mode_x
        }
        _ => D2D1_EXTEND_MODE_CLAMP,
    }
}

unsafe fn bb_get_extend_mode_y_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::BitmapBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_mode_y
        }
        _ => D2D1_EXTEND_MODE_CLAMP,
    }
}

unsafe fn bb_get_interpolation_mode_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::BitmapBrush { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .interpolation_mode
        }
        _ => D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
    }
}

unsafe fn bb_get_bitmap_impl(this: *mut c_void, pp_bitmap: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_bitmap) {
        return;
    }
    unsafe { ptr::write_unaligned(pp_bitmap, ptr::null_mut()) };
    if let Some(D2d1Payload::BitmapBrush { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let bmp = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bitmap_obj;
        if !bmp.is_null() {
            unsafe { com_add_ref_raw(bmp) };
            unsafe { ptr::write_unaligned(pp_bitmap, bmp) };
        }
    }
}

d2d1_com_fn!(bb_set_extend_mode_x(this: *mut c_void, mode: u32) => bb_set_extend_mode_x_impl);
d2d1_com_fn!(bb_set_extend_mode_y(this: *mut c_void, mode: u32) => bb_set_extend_mode_y_impl);
d2d1_com_fn!(bb_set_interpolation_mode(this: *mut c_void, mode: u32) => bb_set_interpolation_mode_impl);
d2d1_com_fn!(bb_set_bitmap(this: *mut c_void, bitmap: *mut c_void) => bb_set_bitmap_impl);
d2d1_com_fn!(bb_get_extend_mode_x(this: *mut c_void) -> u32 => bb_get_extend_mode_x_impl);
d2d1_com_fn!(bb_get_extend_mode_y(this: *mut c_void) -> u32 => bb_get_extend_mode_y_impl);
d2d1_com_fn!(bb_get_interpolation_mode(this: *mut c_void) -> u32 => bb_get_interpolation_mode_impl);
d2d1_com_fn!(bb_get_bitmap(this: *mut c_void, pp_bitmap: *mut *mut c_void) => bb_get_bitmap_impl);

// ---- ID2D1StrokeStyle ----

macro_rules! stroke_prop_getter {
    ($fn_name:ident, $ret:ty, $default:expr, $field:ident) => {
        unsafe fn $fn_name(this: *mut c_void) -> $ret {
            match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
                Some(D2d1Payload::StrokeStyle { state, .. }) => state.props.$field,
                _ => $default,
            }
        }
    };
}

stroke_prop_getter!(ss_get_start_cap_impl, u32, 0, start_cap);
stroke_prop_getter!(ss_get_end_cap_impl, u32, 0, end_cap);
stroke_prop_getter!(ss_get_dash_cap_impl, u32, 0, dash_cap);
stroke_prop_getter!(ss_get_miter_limit_impl, f32, 10.0, miter_limit);
stroke_prop_getter!(ss_get_line_join_impl, u32, 0, line_join);
stroke_prop_getter!(ss_get_dash_offset_impl, f32, 0.0, dash_offset);
stroke_prop_getter!(ss_get_dash_style_impl, u32, 0, dash_style);

unsafe fn ss_get_dashes_count_impl(this: *mut c_void) -> u32 {
    match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::StrokeStyle { state, .. }) => state.dashes.len() as u32,
        _ => 0,
    }
}

unsafe fn ss_get_dashes_impl(this: *mut c_void, out: *mut f32, count: u32) {
    if !is_valid_mut_ptr(out) || count == 0 {
        return;
    }
    if let Some(D2d1Payload::StrokeStyle { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let n = (count as usize).min(state.dashes.len());
        for (i, dash) in state.dashes.iter().enumerate().take(n) {
            unsafe { ptr::write_unaligned(out.add(i), *dash) };
        }
    }
}

d2d1_com_fn!(ss_get_start_cap(this: *mut c_void) -> u32 => ss_get_start_cap_impl);
d2d1_com_fn!(ss_get_end_cap(this: *mut c_void) -> u32 => ss_get_end_cap_impl);
d2d1_com_fn!(ss_get_dash_cap(this: *mut c_void) -> u32 => ss_get_dash_cap_impl);
d2d1_com_fn!(ss_get_miter_limit(this: *mut c_void) -> f32 => ss_get_miter_limit_impl);
d2d1_com_fn!(ss_get_line_join(this: *mut c_void) -> u32 => ss_get_line_join_impl);
d2d1_com_fn!(ss_get_dash_offset(this: *mut c_void) -> f32 => ss_get_dash_offset_impl);
d2d1_com_fn!(ss_get_dash_style(this: *mut c_void) -> u32 => ss_get_dash_style_impl);
d2d1_com_fn!(ss_get_dashes_count(this: *mut c_void) -> u32 => ss_get_dashes_count_impl);
d2d1_com_fn!(ss_get_dashes(this: *mut c_void, out: *mut f32, count: u32) => ss_get_dashes_impl);

// ---- ID2D1DrawingStateBlock ----

unsafe fn dsb_get_desc_impl(this: *mut c_void, out: *mut D2d1DrawingStateDescription) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    let desc = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::DrawingStateBlock { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .desc
        }
        _ => D2d1DrawingStateDescription::default(),
    };
    unsafe { ptr::write_unaligned(out, desc) };
}

unsafe fn dsb_set_desc_impl(this: *mut c_void, desc: *const D2d1DrawingStateDescription) {
    if !is_valid_ptr(desc) {
        return;
    }
    if let Some(D2d1Payload::DrawingStateBlock { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .desc = unsafe { ptr::read_unaligned(desc) };
    }
}

unsafe fn dsb_set_trp_impl(this: *mut c_void, trp: *mut c_void) {
    if let Some(D2d1Payload::DrawingStateBlock { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_valid_mut_ptr(trp) {
            unsafe { com_add_ref_raw(trp) };
        }
        if let Some(old) = g.text_rendering_params.replace(trp) {
            if is_valid_mut_ptr(old) {
                unsafe { com_release_raw(old) };
            }
        }
    }
}

unsafe fn dsb_get_trp_impl(this: *mut c_void, out: *mut *mut c_void) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
    if let Some(D2d1Payload::DrawingStateBlock { state, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    {
        if let Some(p) = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .text_rendering_params
        {
            if is_valid_mut_ptr(p) {
                unsafe { com_add_ref_raw(p) };
                unsafe { ptr::write_unaligned(out, p) };
            }
        }
    }
}

d2d1_com_fn!(dsb_get_desc(this: *mut c_void, out: *mut D2d1DrawingStateDescription) => dsb_get_desc_impl);
d2d1_com_fn!(dsb_set_desc(this: *mut c_void, desc: *const D2d1DrawingStateDescription) => dsb_set_desc_impl);
d2d1_com_fn!(dsb_set_trp(this: *mut c_void, trp: *mut c_void) => dsb_set_trp_impl);
d2d1_com_fn!(dsb_get_trp(this: *mut c_void, out: *mut *mut c_void) => dsb_get_trp_impl);

// ---- ID2D1Layer ----

unsafe fn layer_get_size_impl(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let sz = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::Layer { state, .. }) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .size
        }
        _ => D2d1SizeF::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, sz) };
    }
    out
}

d2d1_com_fn!(layer_get_size(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF => layer_get_size_impl);

// ---- ID2D1Bitmap ----

unsafe fn bmp_get_size_impl(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let sz = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::Bitmap { surface, .. }) => {
            let s = surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            D2d1SizeF {
                width: (s.width as f32) * D2D1_DEFAULT_DPI / s.dpi_x,
                height: (s.height as f32) * D2D1_DEFAULT_DPI / s.dpi_y,
            }
        }
        _ => D2d1SizeF::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, sz) };
    }
    out
}

unsafe fn bmp_get_pixel_size_impl(this: *mut c_void, out: *mut D2d1SizeU) -> *mut D2d1SizeU {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let sz = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::Bitmap { surface, .. }) => {
            let s = surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            D2d1SizeU {
                width: s.width,
                height: s.height,
            }
        }
        _ => D2d1SizeU::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, sz) };
    }
    out
}

unsafe fn bmp_get_pixel_format_impl(
    this: *mut c_void,
    out: *mut D2d1PixelFormat,
) -> *mut D2d1PixelFormat {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let pf = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::Bitmap { surface, .. }) => {
            surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .format
        }
        _ => D2d1PixelFormat::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, pf) };
    }
    out
}

unsafe fn bmp_get_dpi_impl(this: *mut c_void, dpi_x: *mut f32, dpi_y: *mut f32) {
    let (x, y) = match (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload) {
        Some(D2d1Payload::Bitmap { surface, .. }) => {
            let s = surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (s.dpi_x, s.dpi_y)
        }
        _ => (D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI),
    };
    if is_valid_mut_ptr(dpi_x) {
        unsafe { ptr::write_unaligned(dpi_x, x) };
    }
    if is_valid_mut_ptr(dpi_y) {
        unsafe { ptr::write_unaligned(dpi_y, y) };
    }
}

unsafe fn bmp_copy_from_bitmap_impl(
    this: *mut c_void,
    dest_pt: *const D2d1Point2U,
    src_bmp: *mut c_void,
    src_rect: *const D2d1RectU,
) -> i32 {
    let Some(D2d1Payload::Bitmap { surface, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let Some(D2d1Payload::Bitmap {
        surface: src_surface,
        ..
    }) = (unsafe { valid_d2d1_obj(src_bmp) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let pt = if is_valid_ptr(dest_pt) {
        unsafe { ptr::read_unaligned(dest_pt) }
    } else {
        D2d1Point2U::default()
    };
    let sr = if is_valid_ptr(src_rect) {
        Some(unsafe { ptr::read_unaligned(src_rect) })
    } else {
        None
    };
    let src_clone = src_surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let mut dst = surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    dst.copy_from_surface(pt, &src_clone, sr)
}

unsafe fn bmp_copy_from_rt_impl(
    this: *mut c_void,
    dest_pt: *const D2d1Point2U,
    src_rt: *mut c_void,
    src_rect: *const D2d1RectU,
) -> i32 {
    let Some(D2d1Payload::Bitmap { surface, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let Some(D2d1Payload::RenderTarget {
        state: rt_state, ..
    }) = (unsafe { valid_d2d1_obj(src_rt) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let pt = if is_valid_ptr(dest_pt) {
        unsafe { ptr::read_unaligned(dest_pt) }
    } else {
        D2d1Point2U::default()
    };
    let sr = if is_valid_ptr(src_rect) {
        Some(unsafe { ptr::read_unaligned(src_rect) })
    } else {
        None
    };
    let src_clone = rt_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let mut dst = surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    dst.copy_from_surface(pt, &src_clone, sr)
}

unsafe fn bmp_copy_from_memory_impl(
    this: *mut c_void,
    dst_rect: *const D2d1RectU,
    src_data: *const c_void,
    pitch: u32,
) -> i32 {
    let Some(D2d1Payload::Bitmap { surface, .. }) =
        (unsafe { valid_d2d1_obj(this) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let dr = if is_valid_ptr(dst_rect) {
        Some(unsafe { ptr::read_unaligned(dst_rect) })
    } else {
        None
    };
    let mut dst = surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    dst.copy_from_memory(dr, src_data.cast::<u8>(), pitch)
}

d2d1_com_fn!(bmp_get_size(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF => bmp_get_size_impl);
d2d1_com_fn!(bmp_get_pixel_size(this: *mut c_void, out: *mut D2d1SizeU) -> *mut D2d1SizeU => bmp_get_pixel_size_impl);
d2d1_com_fn!(bmp_get_pixel_format(this: *mut c_void, out: *mut D2d1PixelFormat) -> *mut D2d1PixelFormat => bmp_get_pixel_format_impl);
d2d1_com_fn!(bmp_get_dpi(this: *mut c_void, dpi_x: *mut f32, dpi_y: *mut f32) => bmp_get_dpi_impl);
d2d1_com_fn!(bmp_copy_from_bitmap(this: *mut c_void, dest_pt: *const D2d1Point2U, src_bmp: *mut c_void, src_rect: *const D2d1RectU) -> i32 => bmp_copy_from_bitmap_impl);
d2d1_com_fn!(bmp_copy_from_rt(this: *mut c_void, dest_pt: *const D2d1Point2U, src_rt: *mut c_void, src_rect: *const D2d1RectU) -> i32 => bmp_copy_from_rt_impl);
d2d1_com_fn!(bmp_copy_from_memory(this: *mut c_void, dst_rect: *const D2d1RectU, src_data: *const c_void, pitch: u32) -> i32 => bmp_copy_from_memory_impl);

// ---- ID2D1Geometry & Subclasses ----

fn geometry_data(ptr: *mut c_void) -> Option<Arc<GeometryData>> {
    match (unsafe { valid_d2d1_obj(ptr) }).map(|o| &o.payload) {
        Some(D2d1Payload::Geometry(g)) => Some(Arc::clone(g)),
        _ => None,
    }
}

unsafe fn read_opt_matrix(ptr: *const D2d1Matrix3x2F) -> D2d1Matrix3x2F {
    if is_valid_ptr(ptr) {
        unsafe { ptr::read_unaligned(ptr) }
    } else {
        D2d1Matrix3x2F::identity()
    }
}

unsafe fn geo_get_bounds_impl(
    this: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    bounds: *mut D2d1RectF,
) -> i32 {
    if !is_valid_mut_ptr(bounds) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    unsafe { ptr::write_unaligned(bounds, figures_bounds(&figs)) };
    S_OK
}

unsafe fn geo_get_widened_bounds_impl(
    this: *mut c_void,
    stroke_width: f32,
    _stroke_style: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    _flattening_tolerance: f32,
    bounds: *mut D2d1RectF,
) -> i32 {
    if !is_valid_mut_ptr(bounds) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    let mut b = figures_bounds(&figs);
    let hw = stroke_width.abs() * 0.5;
    b.left -= hw;
    b.top -= hw;
    b.right += hw;
    b.bottom += hw;
    unsafe { ptr::write_unaligned(bounds, b) };
    S_OK
}

fn snapshot_stroke_style(ptr: *mut c_void) -> Option<StrokeStyleState> {
    if ptr.is_null() {
        return None;
    }
    match (unsafe { valid_d2d1_obj(ptr) }).map(|o| &o.payload) {
        Some(D2d1Payload::StrokeStyle { state, .. }) => Some((**state).clone()),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct DashSegment {
    a: D2d1Point2F,
    b: D2d1Point2F,
    dir: D2d1Point2F,
    len: f32,
    cap_a: u32,
    cap_b: u32,
}

#[derive(Clone, Copy)]
struct StrokeJoint {
    prev_dir: D2d1Point2F,
    corner: D2d1Point2F,
    next_dir: D2d1Point2F,
}

fn resolve_dash_pattern(style: &StrokeStyleState, sw: f32) -> Option<(Vec<f32>, f32, f32)> {
    let raw: Vec<f32> = match style.props.dash_style {
        D2D1_DASH_STYLE_SOLID => return None,
        D2D1_DASH_STYLE_DASH => vec![2.0, 2.0],
        D2D1_DASH_STYLE_DOT => vec![0.0, 2.0],
        D2D1_DASH_STYLE_DASH_DOT => vec![2.0, 2.0, 0.0, 2.0],
        D2D1_DASH_STYLE_DASH_DOT_DOT => vec![2.0, 2.0, 0.0, 2.0, 0.0, 2.0],
        D2D1_DASH_STYLE_CUSTOM => {
            if style.dashes.is_empty() {
                return None;
            }
            let mut v: Vec<f32> = style
                .dashes
                .iter()
                .map(|&d| if d.is_finite() && d > 0.0 { d } else { 0.0 })
                .collect();
            if v.len() % 2 == 1 {
                // Direct2D repeats an odd-length custom dash array once so dash/gap pairs balance.
                let clone = v.clone();
                v.extend(clone);
            }
            v
        }
        _ => return None,
    };
    let scaled: Vec<f32> = raw.into_iter().map(|d| d * sw).collect();
    let period: f32 = scaled.iter().sum();
    if !period.is_finite() || period <= 1e-6 {
        return None;
    }
    let raw_off = style.props.dash_offset * sw;
    let phase = if raw_off.is_finite() {
        raw_off.rem_euclid(period)
    } else {
        0.0
    };
    Some((scaled, period, phase))
}

fn build_dash_geometry(
    points: &[D2d1Point2F],
    closed: bool,
    stroke_width: f32,
    style: &StrokeStyleState,
    segments: &mut Vec<DashSegment>,
    joints: &mut Vec<StrokeJoint>,
) {
    if points.len() < 2 || !stroke_width.is_finite() {
        return;
    }
    let sw = stroke_width.abs().max(0.5);
    let start_cap = style.props.start_cap;
    let end_cap = style.props.end_cap;
    let dash_cap = style.props.dash_cap;
    let n = points.len();
    let edge_count = if closed { n } else { n - 1 };

    let mut edges: Vec<(D2d1Point2F, D2d1Point2F, D2d1Point2F, f32)> =
        Vec::with_capacity(edge_count);
    for i in 0..edge_count {
        let a = points[i];
        let b = points[(i + 1) % n];
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = dx.hypot(dy);
        if len > 1e-6 {
            edges.push((
                a,
                b,
                D2d1Point2F {
                    x: dx / len,
                    y: dy / len,
                },
                len,
            ));
        }
    }
    if edges.is_empty() {
        return;
    }

    let Some((pattern, _period, phase)) = resolve_dash_pattern(style, sw) else {
        // Solid stroke honoring start/end caps and line joins.
        let total = edges.len();
        for (i, &(a, b, dir, len)) in edges.iter().enumerate() {
            if segments.len() >= D2D1_MAX_DASH_SEGMENTS {
                break;
            }
            let cap_a = if !closed && i == 0 {
                start_cap
            } else {
                D2D1_CAP_STYLE_FLAT
            };
            let cap_b = if !closed && i + 1 == total {
                end_cap
            } else {
                D2D1_CAP_STYLE_FLAT
            };
            segments.push(DashSegment {
                a,
                b,
                dir,
                len,
                cap_a,
                cap_b,
            });
            if i + 1 < total || closed {
                let next = edges[(i + 1) % total];
                joints.push(StrokeJoint {
                    prev_dir: dir,
                    corner: b,
                    next_dir: next.2,
                });
            }
        }
        return;
    };

    // Locate initial dash/gap entry from phase.
    let mut pat_idx = 0usize;
    let mut rem_phase = phase;
    while pat_idx + 1 < pattern.len() && rem_phase >= pattern[pat_idx] {
        rem_phase -= pattern[pat_idx];
        pat_idx += 1;
    }
    let mut is_dash = (pat_idx & 1) == 0;
    let mut remaining = (pattern[pat_idx] - rem_phase).max(0.0);

    let total = edges.len();
    let mut prev_ended_in_dash: Option<D2d1Point2F> = None;
    for (ei, &(p0, p1, dir, edge_len)) in edges.iter().enumerate() {
        let mut edge_pos = 0.0f32;
        let mut first_on_edge = true;
        let mut edge_ended_in_dash = false;
        let mut zero_run_guard = 0usize;

        while edge_pos < edge_len - 1e-6 && segments.len() < D2D1_MAX_DASH_SEGMENTS {
            if remaining <= 1e-6 {
                zero_run_guard += 1;
                if zero_run_guard > pattern.len() + 2 {
                    break;
                }
                if is_dash {
                    // Emit zero-length dot (visible with ROUND/SQUARE/TRIANGLE dash caps).
                    let t = edge_pos / edge_len;
                    let pt = D2d1Point2F {
                        x: p0.x + (p1.x - p0.x) * t,
                        y: p0.y + (p1.y - p0.y) * t,
                    };
                    segments.push(DashSegment {
                        a: pt,
                        b: pt,
                        dir,
                        len: 0.0,
                        cap_a: dash_cap,
                        cap_b: dash_cap,
                    });
                }
                pat_idx = (pat_idx + 1) % pattern.len();
                is_dash = (pat_idx & 1) == 0;
                remaining = pattern[pat_idx];
                continue;
            }
            zero_run_guard = 0;

            let step = remaining.min(edge_len - edge_pos);
            let at_edge_start = first_on_edge;
            let at_edge_end = edge_pos + step >= edge_len - 1e-6;
            first_on_edge = false;

            if is_dash {
                let t0 = edge_pos / edge_len;
                let t1 = (edge_pos + step) / edge_len;
                let a = D2d1Point2F {
                    x: p0.x + (p1.x - p0.x) * t0,
                    y: p0.y + (p1.y - p0.y) * t0,
                };
                let b = D2d1Point2F {
                    x: p0.x + (p1.x - p0.x) * t1,
                    y: p0.y + (p1.y - p0.y) * t1,
                };
                let continued_start = at_edge_start && prev_ended_in_dash.is_some();
                if continued_start {
                    if let Some(prev_dir) = prev_ended_in_dash {
                        joints.push(StrokeJoint {
                            prev_dir,
                            corner: a,
                            next_dir: dir,
                        });
                    }
                }
                let cap_a = if !closed && ei == 0 && at_edge_start {
                    start_cap
                } else if continued_start {
                    D2D1_CAP_STYLE_FLAT
                } else {
                    dash_cap
                };
                let continues_end =
                    at_edge_end && (ei + 1 < total || closed) && remaining - step > 1e-6;
                let cap_b = if !closed && ei + 1 == total && at_edge_end {
                    end_cap
                } else if continues_end {
                    D2D1_CAP_STYLE_FLAT
                } else {
                    dash_cap
                };
                segments.push(DashSegment {
                    a,
                    b,
                    dir,
                    len: step,
                    cap_a,
                    cap_b,
                });
                edge_ended_in_dash = continues_end;
            } else {
                edge_ended_in_dash = false;
            }

            edge_pos += step;
            remaining -= step;
            if remaining <= 1e-6 {
                pat_idx = (pat_idx + 1) % pattern.len();
                is_dash = (pat_idx & 1) == 0;
                remaining = pattern[pat_idx];
            }
        }

        prev_ended_in_dash = if edge_ended_in_dash { Some(dir) } else { None };
    }
}

#[inline]
fn dist_to_dash_segment(pt: D2d1Point2F, seg: &DashSegment, hw: f32) -> f32 {
    let rx = pt.x - seg.a.x;
    let ry = pt.y - seg.a.y;
    let u = rx * seg.dir.x + ry * seg.dir.y;
    let v = -rx * seg.dir.y + ry * seg.dir.x;
    let av = v.abs();

    if seg.len <= 1e-6 {
        return match seg.cap_a {
            D2D1_CAP_STYLE_ROUND => rx.hypot(ry) - hw,
            D2D1_CAP_STYLE_SQUARE => u.abs().max(av) - hw,
            D2D1_CAP_STYLE_TRIANGLE => (u.abs() + av - hw) * std::f32::consts::FRAC_1_SQRT_2,
            _ => f32::INFINITY,
        };
    }

    if u < 0.0 {
        return match seg.cap_a {
            D2D1_CAP_STYLE_ROUND => rx.hypot(ry) - hw,
            D2D1_CAP_STYLE_SQUARE => {
                let dx = -u - hw;
                let dy = av - hw;
                dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
            }
            D2D1_CAP_STYLE_TRIANGLE => {
                let over = -u;
                if over > hw {
                    (over - hw).hypot(av)
                } else {
                    (over + av - hw) * std::f32::consts::FRAC_1_SQRT_2
                }
            }
            _ => {
                let dx = -u;
                let dy = av - hw;
                dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
            }
        };
    }
    if u > seg.len {
        let ex = u - seg.len;
        return match seg.cap_b {
            D2D1_CAP_STYLE_ROUND => {
                let dx = pt.x - seg.b.x;
                let dy = pt.y - seg.b.y;
                dx.hypot(dy) - hw
            }
            D2D1_CAP_STYLE_SQUARE => {
                let dx = ex - hw;
                let dy = av - hw;
                dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
            }
            D2D1_CAP_STYLE_TRIANGLE => {
                if ex > hw {
                    (ex - hw).hypot(av)
                } else {
                    (ex + av - hw) * std::f32::consts::FRAC_1_SQRT_2
                }
            }
            _ => {
                let dx = ex;
                let dy = av - hw;
                dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
            }
        };
    }
    av - hw
}

#[inline]
fn dist_to_joint(
    pt: D2d1Point2F,
    j: &StrokeJoint,
    hw: f32,
    line_join: u32,
    miter_limit: f32,
) -> f32 {
    let rx = pt.x - j.corner.x;
    let ry = pt.y - j.corner.y;
    let dist_c = rx.hypot(ry);
    if dist_c > hw * miter_limit.max(1.0) + hw + 1.0 {
        return f32::INFINITY;
    }
    let cross = j.prev_dir.x * j.next_dir.y - j.prev_dir.y * j.next_dir.x;
    if cross.abs() <= 1e-4 {
        return dist_c - hw;
    }
    let sign = if cross > 0.0 { -1.0 } else { 1.0 };
    let n1 = D2d1Point2F {
        x: -j.prev_dir.y * sign,
        y: j.prev_dir.x * sign,
    };
    let n2 = D2d1Point2F {
        x: -j.next_dir.y * sign,
        y: j.next_dir.x * sign,
    };
    match line_join {
        D2D1_LINE_JOIN_ROUND => dist_c - hw,
        D2D1_LINE_JOIN_BEVEL => {
            let mut bx = n1.x + n2.x;
            let mut by = n1.y + n2.y;
            let blen = bx.hypot(by);
            if blen <= 1e-5 {
                return f32::INFINITY;
            }
            bx /= blen;
            by /= blen;
            let bevel_lim = (n1.x * bx + n1.y * by) * hw;
            let side1 = rx * n1.x + ry * n1.y;
            let side2 = rx * n2.x + ry * n2.y;
            if side1 >= 0.0 && side2 >= 0.0 {
                (rx * bx + ry * by - bevel_lim).max((side1 - hw).max(side2 - hw))
            } else {
                f32::INFINITY
            }
        }
        _ => {
            // MITER / MITER_OR_BEVEL.
            let dot = (-j.prev_dir.x * j.next_dir.x - j.prev_dir.y * j.next_dir.y).clamp(-1.0, 1.0);
            let half_sin = ((1.0 - dot) * 0.5).max(0.0).sqrt();
            let ratio = if half_sin <= 1e-5 {
                f32::INFINITY
            } else {
                1.0 / half_sin
            };
            let limit = miter_limit.max(1.0);
            let side1 = rx * n1.x + ry * n1.y - hw;
            let side2 = rx * n2.x + ry * n2.y - hw;
            let d_miter = side1.max(side2);
            if ratio <= limit {
                if rx * j.prev_dir.x + ry * j.prev_dir.y >= -hw
                    && rx * (-j.next_dir.x) + ry * (-j.next_dir.y) >= -hw
                {
                    d_miter
                } else {
                    f32::INFINITY
                }
            } else {
                let mut bx = n1.x + n2.x;
                let mut by = n1.y + n2.y;
                let blen = bx.hypot(by);
                if blen <= 1e-5 {
                    return f32::INFINITY;
                }
                bx /= blen;
                by /= blen;
                let lim_dist = if line_join == D2D1_LINE_JOIN_MITER_OR_BEVEL {
                    (n1.x * bx + n1.y * by) * hw
                } else {
                    hw * limit
                };
                d_miter.max(rx * bx + ry * by - lim_dist)
            }
        }
    }
}

fn min_signed_dist_styled(
    pt: D2d1Point2F,
    hw: f32,
    segments: &[DashSegment],
    joints: &[StrokeJoint],
    line_join: u32,
    miter_limit: f32,
) -> f32 {
    let mut best = f32::INFINITY;
    for seg in segments {
        let d = dist_to_dash_segment(pt, seg, hw);
        if d < best {
            best = d;
        }
    }
    for j in joints {
        let d = dist_to_joint(pt, j, hw, line_join, miter_limit);
        if d < best {
            best = d;
        }
    }
    best
}

fn flatten_rect_points(r: &D2d1RectF) -> [D2d1Point2F; 4] {
    [
        D2d1Point2F {
            x: r.left,
            y: r.top,
        },
        D2d1Point2F {
            x: r.right,
            y: r.top,
        },
        D2d1Point2F {
            x: r.right,
            y: r.bottom,
        },
        D2d1Point2F {
            x: r.left,
            y: r.bottom,
        },
    ]
}

fn flatten_rounded_rect_points(rr: &D2d1RoundedRect) -> Vec<D2d1Point2F> {
    let r = rr.rect;
    let hw = ((r.right - r.left) * 0.5).max(0.0);
    let hh = ((r.bottom - r.top) * 0.5).max(0.0);
    let rx = rr.radius_x.abs().min(hw);
    let ry = rr.radius_y.abs().min(hh);
    if rx <= 1e-4 || ry <= 1e-4 {
        return flatten_rect_points(&r).to_vec();
    }
    const SEG: usize = 12;
    let mut pts = Vec::with_capacity(SEG * 4 + 4);
    let corners = [
        (r.right - rx, r.top + ry, -std::f32::consts::FRAC_PI_2, 0.0),
        (
            r.right - rx,
            r.bottom - ry,
            0.0,
            std::f32::consts::FRAC_PI_2,
        ),
        (
            r.left + rx,
            r.bottom - ry,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
        ),
        (
            r.left + rx,
            r.top + ry,
            std::f32::consts::PI,
            3.0 * std::f32::consts::FRAC_PI_2,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for i in 0..=SEG {
            let t = (i as f32) / (SEG as f32);
            let a = a0 + (a1 - a0) * t;
            pts.push(D2d1Point2F {
                x: cx + rx * a.cos(),
                y: cy + ry * a.sin(),
            });
        }
    }
    pts
}

fn flatten_ellipse_points(e: &D2d1Ellipse) -> Vec<D2d1Point2F> {
    let rx = e.radius_x.abs();
    let ry = e.radius_y.abs();
    let segs = ((rx.max(ry) * 2.0).clamp(32.0, 128.0)) as usize;
    let mut pts = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = (i as f32) * std::f32::consts::TAU / (segs as f32);
        pts.push(D2d1Point2F {
            x: e.point.x + rx * a.cos(),
            y: e.point.y + ry * a.sin(),
        });
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn rasterize_styled_stroke(
    surf: &mut PixelSurface,
    bounds: (u32, u32, u32, u32),
    inv: &D2d1Matrix3x2F,
    brush: &BrushSnapshot,
    hw: f32,
    antialiased: bool,
    wpp: f32,
    segments: &[DashSegment],
    joints: &[StrokeJoint],
    line_join: u32,
    miter_limit: f32,
) {
    let (x0, y0, x1, y1) = bounds;
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = min_signed_dist_styled(wp, hw, segments, joints, line_join, miter_limit);
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn geo_stroke_contains_point_impl(
    this: *mut c_void,
    point: D2d1Point2F,
    stroke_width: f32,
    stroke_style: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    _flattening_tolerance: f32,
    contains: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(contains) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    let hw = stroke_width.abs() * 0.5;
    let hit = if let Some(style) = snapshot_stroke_style(stroke_style) {
        let mut segs = Vec::new();
        let mut joints = Vec::new();
        for fig in &figs {
            build_dash_geometry(
                &fig.points,
                fig.closed,
                stroke_width,
                &style,
                &mut segs,
                &mut joints,
            );
        }
        min_signed_dist_styled(
            point,
            hw,
            &segs,
            &joints,
            style.props.line_join,
            style.props.miter_limit,
        ) <= 0.0
    } else {
        min_dist_to_stroke(point, &figs) <= hw
    };
    unsafe { ptr::write_unaligned(contains, i32::from(hit)) };
    S_OK
}

unsafe fn geo_fill_contains_point_impl(
    this: *mut c_void,
    point: D2d1Point2F,
    world_transform: *const D2d1Matrix3x2F,
    _flattening_tolerance: f32,
    contains: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(contains) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (fill_mode, figs) = flatten_geometry(&g, &m);
    let hit = point_in_figures(point, &figs, fill_mode);
    unsafe { ptr::write_unaligned(contains, i32::from(hit)) };
    S_OK
}

unsafe fn geo_compare_impl(
    _this: *mut c_void,
    _input: *mut c_void,
    _transform: *const D2d1Matrix3x2F,
    _tol: f32,
    relation: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(relation) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(relation, 0) };
    E_NOTIMPL
}

unsafe fn emit_figures_to_sink(sink: *mut c_void, figs: &[PathFigure]) {
    if !is_valid_mut_ptr(sink) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type BeginFn = unsafe extern "win64" fn(*mut c_void, D2d1Point2F, u32);
        type AddLinesFn = unsafe extern "win64" fn(*mut c_void, *const D2d1Point2F, u32);
        type EndFn = unsafe extern "win64" fn(*mut c_void, u32);
        let begin_fn: BeginFn = unsafe { wic_vslot(sink, 5) };
        let lines_fn: AddLinesFn = unsafe { wic_vslot(sink, 6) };
        let end_fn: EndFn = unsafe { wic_vslot(sink, 8) };
        for fig in figs {
            if let Some(&first) = fig.points.first() {
                let fb = if fig.filled {
                    D2D1_FIGURE_BEGIN_FILLED
                } else {
                    D2D1_FIGURE_BEGIN_HOLLOW
                };
                unsafe { begin_fn(sink, first, fb) };
                if fig.points.len() > 1 {
                    unsafe {
                        lines_fn(
                            sink,
                            fig.points[1..].as_ptr(),
                            (fig.points.len() - 1) as u32,
                        )
                    };
                }
                let fe = if fig.closed {
                    D2D1_FIGURE_END_CLOSED
                } else {
                    D2D1_FIGURE_END_OPEN
                };
                unsafe { end_fn(sink, fe) };
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        type BeginFn = unsafe extern "system" fn(*mut c_void, D2d1Point2F, u32);
        type AddLinesFn = unsafe extern "system" fn(*mut c_void, *const D2d1Point2F, u32);
        type EndFn = unsafe extern "system" fn(*mut c_void, u32);
        let begin_fn: BeginFn = unsafe { wic_vslot(sink, 5) };
        let lines_fn: AddLinesFn = unsafe { wic_vslot(sink, 6) };
        let end_fn: EndFn = unsafe { wic_vslot(sink, 8) };
        for fig in figs {
            if let Some(&first) = fig.points.first() {
                let fb = if fig.filled {
                    D2D1_FIGURE_BEGIN_FILLED
                } else {
                    D2D1_FIGURE_BEGIN_HOLLOW
                };
                unsafe { begin_fn(sink, first, fb) };
                if fig.points.len() > 1 {
                    unsafe {
                        lines_fn(
                            sink,
                            fig.points[1..].as_ptr(),
                            (fig.points.len() - 1) as u32,
                        )
                    };
                }
                let fe = if fig.closed {
                    D2D1_FIGURE_END_CLOSED
                } else {
                    D2D1_FIGURE_END_OPEN
                };
                unsafe { end_fn(sink, fe) };
            }
        }
    }
}

unsafe fn geo_simplify_impl(
    this: *mut c_void,
    _option: u32,
    world_transform: *const D2d1Matrix3x2F,
    _tol: f32,
    sink: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(sink) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    unsafe { emit_figures_to_sink(sink, &figs) };
    S_OK
}

unsafe fn geo_tessellate_impl(
    _this: *mut c_void,
    _transform: *const D2d1Matrix3x2F,
    _tol: f32,
    _sink: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe fn geo_combine_impl(
    this: *mut c_void,
    input: *mut c_void,
    combine_mode: u32,
    input_transform: *const D2d1Matrix3x2F,
    _tol: f32,
    sink: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(sink) {
        return E_POINTER;
    }
    let Some(g1) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let Some(g2) = geometry_data(input) else {
        return E_INVALIDARG;
    };
    let (_, mut figs1) = flatten_geometry(&g1, &D2d1Matrix3x2F::identity());
    let m2 = unsafe { read_opt_matrix(input_transform) };
    let (_, figs2) = flatten_geometry(&g2, &m2);
    match combine_mode {
        D2D1_COMBINE_MODE_UNION | D2D1_COMBINE_MODE_XOR => {
            figs1.extend(figs2);
            unsafe { emit_figures_to_sink(sink, &figs1) };
            S_OK
        }
        D2D1_COMBINE_MODE_INTERSECT | D2D1_COMBINE_MODE_EXCLUDE => E_NOTIMPL,
        _ => E_INVALIDARG,
    }
}

unsafe fn geo_outline_impl(
    this: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    _tol: f32,
    sink: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(sink) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    unsafe { emit_figures_to_sink(sink, &figs) };
    S_OK
}

unsafe fn geo_compute_area_impl(
    this: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    _tol: f32,
    area: *mut f32,
) -> i32 {
    if !is_valid_mut_ptr(area) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    unsafe { ptr::write_unaligned(area, figures_area(&figs)) };
    S_OK
}

unsafe fn geo_compute_length_impl(
    this: *mut c_void,
    world_transform: *const D2d1Matrix3x2F,
    _tol: f32,
    length: *mut f32,
) -> i32 {
    if !is_valid_mut_ptr(length) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let m = unsafe { read_opt_matrix(world_transform) };
    let (_, figs) = flatten_geometry(&g, &m);
    unsafe { ptr::write_unaligned(length, figures_length(&figs)) };
    S_OK
}

unsafe fn geo_compute_point_at_length_impl(
    _this: *mut c_void,
    _length: f32,
    _transform: *const D2d1Matrix3x2F,
    _tol: f32,
    _point: *mut D2d1Point2F,
    _tangent: *mut D2d1Point2F,
) -> i32 {
    E_NOTIMPL
}

unsafe fn geo_widen_impl(
    _this: *mut c_void,
    _stroke_width: f32,
    _stroke_style: *mut c_void,
    _transform: *const D2d1Matrix3x2F,
    _tol: f32,
    _sink: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe fn rect_geo_get_rect_impl(this: *mut c_void, out: *mut D2d1RectF) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::Rectangle(r) = g.kind {
            unsafe { ptr::write_unaligned(out, r) };
        }
    }
}

unsafe fn rrect_geo_get_rect_impl(this: *mut c_void, out: *mut D2d1RoundedRect) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::RoundedRectangle(rr) = g.kind {
            unsafe { ptr::write_unaligned(out, rr) };
        }
    }
}

unsafe fn ellipse_geo_get_ellipse_impl(this: *mut c_void, out: *mut D2d1Ellipse) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::Ellipse(e) = g.kind {
            unsafe { ptr::write_unaligned(out, e) };
        }
    }
}

unsafe fn grp_get_fill_mode_impl(this: *mut c_void) -> u32 {
    match geometry_data(this).map(|g| g.kind.clone()) {
        Some(GeometryKind::Group { fill_mode, .. }) => fill_mode,
        _ => D2D1_FILL_MODE_ALTERNATE,
    }
}

unsafe fn grp_get_count_impl(this: *mut c_void) -> u32 {
    match geometry_data(this) {
        Some(g) => match &g.kind {
            GeometryKind::Group { sources, .. } => sources.len() as u32,
            _ => 0,
        },
        None => 0,
    }
}

unsafe fn grp_get_sources_impl(this: *mut c_void, out: *mut *mut c_void, count: u32) {
    if !is_valid_mut_ptr(out) || count == 0 {
        return;
    }
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::Group { sources, .. } = &g.kind {
            let n = (count as usize).min(sources.len());
            for (i, src) in sources.iter().enumerate().take(n) {
                let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::clone(src)));
                unsafe { ptr::write_unaligned(out.add(i), obj.cast()) };
            }
        }
    }
}

unsafe fn xform_get_source_impl(this: *mut c_void, out: *mut *mut c_void) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::Transformed { source, .. } = &g.kind {
            let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::clone(source)));
            unsafe { ptr::write_unaligned(out, obj.cast()) };
        }
    }
}

unsafe fn xform_get_transform_impl(this: *mut c_void, out: *mut D2d1Matrix3x2F) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    if let Some(g) = geometry_data(this) {
        if let GeometryKind::Transformed { transform, .. } = &g.kind {
            unsafe { ptr::write_unaligned(out, *transform) };
        }
    }
}

unsafe fn path_open_impl(this: *mut c_void, pp_sink: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_sink) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_sink, ptr::null_mut()) };
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let GeometryKind::Path(path) = &g.kind else {
        return E_INVALIDARG;
    };
    {
        let mut p = path
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p.sink_open {
            return D2DERR_WRONG_STATE;
        }
        p.sink_open = true;
    }
    let sink = alloc_d2d1_com(D2d1Payload::GeometrySink {
        path: Arc::clone(path),
    });
    unsafe { ptr::write_unaligned(pp_sink, sink.cast()) };
    S_OK
}

unsafe fn path_stream_impl(this: *mut c_void, sink: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(sink) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let (_, figs) = flatten_geometry(&g, &D2d1Matrix3x2F::identity());
    unsafe { emit_figures_to_sink(sink, &figs) };
    S_OK
}

unsafe fn path_get_segment_count_impl(this: *mut c_void, out: *mut u32) -> i32 {
    if !is_valid_mut_ptr(out) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let GeometryKind::Path(path) = &g.kind else {
        return E_INVALIDARG;
    };
    let c = path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .segment_count;
    unsafe { ptr::write_unaligned(out, c) };
    S_OK
}

unsafe fn path_get_figure_count_impl(this: *mut c_void, out: *mut u32) -> i32 {
    if !is_valid_mut_ptr(out) {
        return E_POINTER;
    }
    let Some(g) = geometry_data(this) else {
        return E_INVALIDARG;
    };
    let GeometryKind::Path(path) = &g.kind else {
        return E_INVALIDARG;
    };
    let c = path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .figures
        .len() as u32;
    unsafe { ptr::write_unaligned(out, c) };
    S_OK
}

d2d1_com_fn!(geo_get_bounds(this: *mut c_void, wt: *const D2d1Matrix3x2F, out: *mut D2d1RectF) -> i32 => geo_get_bounds_impl);
d2d1_com_fn!(geo_get_widened_bounds(this: *mut c_void, sw: f32, ss: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, out: *mut D2d1RectF) -> i32 => geo_get_widened_bounds_impl);
d2d1_com_fn!(geo_stroke_contains_point(this: *mut c_void, pt: D2d1Point2F, sw: f32, ss: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, out: *mut i32) -> i32 => geo_stroke_contains_point_impl);
d2d1_com_fn!(geo_fill_contains_point(this: *mut c_void, pt: D2d1Point2F, wt: *const D2d1Matrix3x2F, tol: f32, out: *mut i32) -> i32 => geo_fill_contains_point_impl);
d2d1_com_fn!(geo_compare(this: *mut c_void, inp: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, rel: *mut u32) -> i32 => geo_compare_impl);
d2d1_com_fn!(geo_simplify(this: *mut c_void, opt: u32, wt: *const D2d1Matrix3x2F, tol: f32, sink: *mut c_void) -> i32 => geo_simplify_impl);
d2d1_com_fn!(geo_tessellate(this: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, sink: *mut c_void) -> i32 => geo_tessellate_impl);
d2d1_com_fn!(geo_combine(this: *mut c_void, inp: *mut c_void, mode: u32, wt: *const D2d1Matrix3x2F, tol: f32, sink: *mut c_void) -> i32 => geo_combine_impl);
d2d1_com_fn!(geo_outline(this: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, sink: *mut c_void) -> i32 => geo_outline_impl);
d2d1_com_fn!(geo_compute_area(this: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, out: *mut f32) -> i32 => geo_compute_area_impl);
d2d1_com_fn!(geo_compute_length(this: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, out: *mut f32) -> i32 => geo_compute_length_impl);
d2d1_com_fn!(geo_compute_point_at_length(this: *mut c_void, len: f32, wt: *const D2d1Matrix3x2F, tol: f32, pt: *mut D2d1Point2F, tan: *mut D2d1Point2F) -> i32 => geo_compute_point_at_length_impl);
d2d1_com_fn!(geo_widen(this: *mut c_void, sw: f32, ss: *mut c_void, wt: *const D2d1Matrix3x2F, tol: f32, sink: *mut c_void) -> i32 => geo_widen_impl);
d2d1_com_fn!(rect_geo_get_rect(this: *mut c_void, out: *mut D2d1RectF) => rect_geo_get_rect_impl);
d2d1_com_fn!(rrect_geo_get_rect(this: *mut c_void, out: *mut D2d1RoundedRect) => rrect_geo_get_rect_impl);
d2d1_com_fn!(ellipse_geo_get_ellipse(this: *mut c_void, out: *mut D2d1Ellipse) => ellipse_geo_get_ellipse_impl);
d2d1_com_fn!(grp_get_fill_mode(this: *mut c_void) -> u32 => grp_get_fill_mode_impl);
d2d1_com_fn!(grp_get_count(this: *mut c_void) -> u32 => grp_get_count_impl);
d2d1_com_fn!(grp_get_sources(this: *mut c_void, out: *mut *mut c_void, count: u32) => grp_get_sources_impl);
d2d1_com_fn!(xform_get_source(this: *mut c_void, out: *mut *mut c_void) => xform_get_source_impl);
d2d1_com_fn!(xform_get_transform(this: *mut c_void, out: *mut D2d1Matrix3x2F) => xform_get_transform_impl);
d2d1_com_fn!(path_open(this: *mut c_void, pp_sink: *mut *mut c_void) -> i32 => path_open_impl);
d2d1_com_fn!(path_stream(this: *mut c_void, sink: *mut c_void) -> i32 => path_stream_impl);
d2d1_com_fn!(path_get_segment_count(this: *mut c_void, out: *mut u32) -> i32 => path_get_segment_count_impl);
d2d1_com_fn!(path_get_figure_count(this: *mut c_void, out: *mut u32) -> i32 => path_get_figure_count_impl);

// ---- ID2D1GeometrySink ----

fn sink_path(ptr: *mut c_void) -> Option<Arc<Mutex<PathGeometryState>>> {
    match (unsafe { valid_d2d1_obj(ptr) }).map(|o| &o.payload) {
        Some(D2d1Payload::GeometrySink { path }) => Some(Arc::clone(path)),
        _ => None,
    }
}

unsafe fn sink_set_fill_mode_impl(this: *mut c_void, fill_mode: u32) {
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.sink_open {
            g.fill_mode = fill_mode;
        }
    }
}

unsafe fn sink_set_segment_flags_impl(_this: *mut c_void, _flags: u32) {}

unsafe fn sink_begin_figure_impl(this: *mut c_void, start: D2d1Point2F, figure_begin: u32) {
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        g.active_figure = Some(PathFigure {
            points: vec![start],
            closed: false,
            filled: figure_begin == D2D1_FIGURE_BEGIN_FILLED,
        });
    }
}

unsafe fn sink_add_lines_impl(this: *mut c_void, points: *const D2d1Point2F, count: u32) {
    if !is_valid_ptr(points) || count == 0 {
        return;
    }
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(fig) = g.active_figure.as_mut() {
            let max_add = D2D1_MAX_PATH_POINTS.saturating_sub(fig.points.len());
            let take = (count as usize).min(max_add);
            for i in 0..take {
                fig.points
                    .push(unsafe { ptr::read_unaligned(points.add(i)) });
            }
            g.segment_count = g.segment_count.saturating_add(take as u32);
        }
    }
}

unsafe fn sink_add_beziers_impl(this: *mut c_void, beziers: *const D2d1BezierSegment, count: u32) {
    if !is_valid_ptr(beziers) || count == 0 {
        return;
    }
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(fig) = g.active_figure.as_mut() {
            let max_segs = (count as usize).min(D2D1_MAX_PATH_POINTS);
            let mut added = 0u32;
            for i in 0..max_segs {
                if fig.points.len() >= D2D1_MAX_PATH_POINTS {
                    break;
                }
                let seg = unsafe { ptr::read_unaligned(beziers.add(i)) };
                let p0 = fig.points.last().copied().unwrap_or_default();
                flatten_cubic(p0, seg.point1, seg.point2, seg.point3, &mut fig.points);
                added = added.saturating_add(1);
            }
            g.segment_count = g.segment_count.saturating_add(added);
        }
    }
}

unsafe fn sink_end_figure_impl(this: *mut c_void, figure_end: u32) {
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(mut fig) = g.active_figure.take() {
            fig.closed = figure_end == D2D1_FIGURE_END_CLOSED;
            if g.figures.len() < D2D1_MAX_GEOMETRY_FIGURES {
                g.figures.push(fig);
            }
        }
    }
}

unsafe fn sink_close_impl(this: *mut c_void) -> i32 {
    let Some(p) = sink_path(this) else {
        return E_INVALIDARG;
    };
    let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !g.sink_open {
        return S_OK;
    }
    if let Some(fig) = g.active_figure.take() {
        if g.figures.len() < D2D1_MAX_GEOMETRY_FIGURES {
            g.figures.push(fig);
        }
    }
    g.sink_open = false;
    S_OK
}

unsafe fn sink_add_line_impl(this: *mut c_void, point: D2d1Point2F) {
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(fig) = g.active_figure.as_mut() {
            if fig.points.len() < D2D1_MAX_PATH_POINTS {
                fig.points.push(point);
                g.segment_count = g.segment_count.saturating_add(1);
            }
        }
    }
}

unsafe fn sink_add_bezier_impl(this: *mut c_void, bezier: *const D2d1BezierSegment) {
    if !is_valid_ptr(bezier) {
        return;
    }
    unsafe { sink_add_beziers_impl(this, bezier, 1) };
}

unsafe fn sink_add_qbezier_impl(this: *mut c_void, bezier: *const D2d1QuadraticBezierSegment) {
    if !is_valid_ptr(bezier) {
        return;
    }
    unsafe { sink_add_qbeziers_impl(this, bezier, 1) };
}

unsafe fn sink_add_qbeziers_impl(
    this: *mut c_void,
    beziers: *const D2d1QuadraticBezierSegment,
    count: u32,
) {
    if !is_valid_ptr(beziers) || count == 0 {
        return;
    }
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(fig) = g.active_figure.as_mut() {
            let max_segs = (count as usize).min(D2D1_MAX_PATH_POINTS);
            let mut added = 0u32;
            for i in 0..max_segs {
                if fig.points.len() >= D2D1_MAX_PATH_POINTS {
                    break;
                }
                let seg = unsafe { ptr::read_unaligned(beziers.add(i)) };
                let p0 = fig.points.last().copied().unwrap_or_default();
                flatten_quadratic(p0, seg.point1, seg.point2, &mut fig.points);
                added = added.saturating_add(1);
            }
            g.segment_count = g.segment_count.saturating_add(added);
        }
    }
}

unsafe fn sink_add_arc_impl(this: *mut c_void, arc: *const D2d1ArcSegment) {
    if !is_valid_ptr(arc) {
        return;
    }
    let seg = unsafe { ptr::read_unaligned(arc) };
    if let Some(p) = sink_path(this) {
        let mut g = p.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.sink_open {
            return;
        }
        if let Some(fig) = g.active_figure.as_mut() {
            if fig.points.len() < D2D1_MAX_PATH_POINTS {
                let p0 = fig.points.last().copied().unwrap_or_default();
                flatten_arc(p0, &seg, &mut fig.points);
                g.segment_count = g.segment_count.saturating_add(1);
            }
        }
    }
}

d2d1_com_fn!(sink_set_fill_mode(this: *mut c_void, fm: u32) => sink_set_fill_mode_impl);
d2d1_com_fn!(sink_set_segment_flags(this: *mut c_void, flags: u32) => sink_set_segment_flags_impl);
d2d1_com_fn!(sink_begin_figure(this: *mut c_void, start: D2d1Point2F, fb: u32) => sink_begin_figure_impl);
d2d1_com_fn!(sink_add_lines(this: *mut c_void, pts: *const D2d1Point2F, count: u32) => sink_add_lines_impl);
d2d1_com_fn!(sink_add_beziers(this: *mut c_void, bz: *const D2d1BezierSegment, count: u32) => sink_add_beziers_impl);
d2d1_com_fn!(sink_end_figure(this: *mut c_void, fe: u32) => sink_end_figure_impl);
d2d1_com_fn!(sink_close(this: *mut c_void) -> i32 => sink_close_impl);
d2d1_com_fn!(sink_add_line(this: *mut c_void, pt: D2d1Point2F) => sink_add_line_impl);
d2d1_com_fn!(sink_add_bezier(this: *mut c_void, bz: *const D2d1BezierSegment) => sink_add_bezier_impl);
d2d1_com_fn!(sink_add_qbezier(this: *mut c_void, bz: *const D2d1QuadraticBezierSegment) => sink_add_qbezier_impl);
d2d1_com_fn!(sink_add_qbeziers(this: *mut c_void, bz: *const D2d1QuadraticBezierSegment, count: u32) => sink_add_qbeziers_impl);
d2d1_com_fn!(sink_add_arc(this: *mut c_void, arc: *const D2d1ArcSegment) => sink_add_arc_impl);

// ---- ID2D1RenderTarget ----

fn rt_parts(ptr: *mut c_void) -> Option<(Arc<D2d1FactoryState>, Arc<Mutex<RenderTargetState>>)> {
    match (unsafe { valid_d2d1_obj(ptr) }).map(|o| &o.payload) {
        Some(D2d1Payload::RenderTarget { factory, state }) => {
            Some((Arc::clone(factory), Arc::clone(state)))
        }
        _ => None,
    }
}

unsafe fn rt_create_bitmap_impl(
    this: *mut c_void,
    size: D2d1SizeU,
    src_data: *const c_void,
    pitch: u32,
    props: *const D2d1BitmapProperties,
    pp_bitmap: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_bitmap) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_bitmap, ptr::null_mut()) };
    let Some((factory, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let (rt_fmt, rt_dpi_x, rt_dpi_y) = {
        let g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = g
            .surface
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.format, s.dpi_x, s.dpi_y)
    };
    let bp = if is_valid_ptr(props) {
        unsafe { ptr::read_unaligned(props) }
    } else {
        D2d1BitmapProperties {
            pixel_format: rt_fmt,
            dpi_x: rt_dpi_x,
            dpi_y: rt_dpi_y,
        }
    };
    let Some(fmt) = resolve_pixel_format(bp.pixel_format, rt_fmt) else {
        return D2DERR_UNSUPPORTED_PIXEL_FORMAT;
    };
    let (dpi_x, dpi_y) = resolve_dpi(bp.dpi_x, bp.dpi_y, rt_dpi_x, rt_dpi_y);
    let Some(mut surf) = PixelSurface::new(size.width, size.height, fmt, dpi_x, dpi_y) else {
        return E_INVALIDARG;
    };
    if is_valid_ptr(src_data) {
        let hr = surf.copy_from_memory(None, src_data.cast::<u8>(), pitch);
        if hr < 0 {
            return hr;
        }
    }
    let bmp = alloc_d2d1_com(D2d1Payload::Bitmap {
        factory,
        surface: Arc::new(Mutex::new(surf)),
    });
    unsafe { ptr::write_unaligned(pp_bitmap, bmp.cast()) };
    S_OK
}

unsafe fn rt_create_bitmap_from_wic_impl(
    this: *mut c_void,
    wic_src: *mut c_void,
    props: *const D2d1BitmapProperties,
    pp_bitmap: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_bitmap) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_bitmap, ptr::null_mut()) };
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let override_props = if is_valid_ptr(props) {
        Some(unsafe { ptr::read_unaligned(props) })
    } else {
        None
    };
    let surf = match unsafe { read_surface_from_wic_source(wic_src, override_props) } {
        Ok(s) => s,
        Err(hr) => return hr,
    };
    let bmp = alloc_d2d1_com(D2d1Payload::Bitmap {
        factory,
        surface: Arc::new(Mutex::new(surf)),
    });
    unsafe { ptr::write_unaligned(pp_bitmap, bmp.cast()) };
    S_OK
}

unsafe fn rt_create_shared_bitmap_impl(
    _this: *mut c_void,
    _riid: *const Guid,
    _data: *mut c_void,
    _props: *const D2d1BitmapProperties,
    pp_bitmap: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_bitmap) {
        unsafe { ptr::write_unaligned(pp_bitmap, ptr::null_mut()) };
    }
    E_NOTIMPL
}

unsafe fn rt_create_bitmap_brush_impl(
    this: *mut c_void,
    bitmap: *mut c_void,
    bbp_ptr: *const D2d1BitmapBrushProperties,
    bp_ptr: *const D2d1BrushProperties,
    pp_brush: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_brush) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_brush, ptr::null_mut()) };
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let (bitmap_obj, surface) = if bitmap.is_null() {
        (ptr::null_mut(), None)
    } else {
        let Some(D2d1Payload::Bitmap { surface, .. }) =
            (unsafe { valid_d2d1_obj(bitmap) }).map(|o| &o.payload)
        else {
            return E_INVALIDARG;
        };
        unsafe { com_add_ref_raw(bitmap) };
        (bitmap, Some(Arc::clone(surface)))
    };
    let bbp = if is_valid_ptr(bbp_ptr) {
        unsafe { ptr::read_unaligned(bbp_ptr) }
    } else {
        D2d1BitmapBrushProperties::default()
    };
    let bp = if is_valid_ptr(bp_ptr) {
        unsafe { ptr::read_unaligned(bp_ptr) }
    } else {
        D2d1BrushProperties::default()
    };
    let brush = alloc_d2d1_com(D2d1Payload::BitmapBrush {
        factory,
        state: Arc::new(Mutex::new(BitmapBrushState {
            bitmap_obj,
            surface,
            extend_mode_x: bbp.extend_mode_x,
            extend_mode_y: bbp.extend_mode_y,
            interpolation_mode: bbp.interpolation_mode,
            opacity: bp.opacity,
            transform: bp.transform,
        })),
    });
    unsafe { ptr::write_unaligned(pp_brush, brush.cast()) };
    S_OK
}

unsafe fn rt_create_solid_brush_impl(
    this: *mut c_void,
    color: *const D2d1ColorF,
    props: *const D2d1BrushProperties,
    pp_brush: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_brush) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_brush, ptr::null_mut()) };
    if !is_valid_ptr(color) {
        return E_POINTER;
    }
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let bp = if is_valid_ptr(props) {
        unsafe { ptr::read_unaligned(props) }
    } else {
        D2d1BrushProperties::default()
    };
    let brush = alloc_d2d1_com(D2d1Payload::SolidColorBrush {
        factory,
        state: Arc::new(Mutex::new(SolidBrushState {
            color: unsafe { ptr::read_unaligned(color) },
            opacity: bp.opacity,
            transform: bp.transform,
        })),
    });
    unsafe { ptr::write_unaligned(pp_brush, brush.cast()) };
    S_OK
}

unsafe fn rt_create_gradient_stops_impl(
    this: *mut c_void,
    stops_ptr: *const D2d1GradientStop,
    count: u32,
    gamma: u32,
    extend_mode: u32,
    pp_stops: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_stops) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_stops, ptr::null_mut()) };
    if !is_valid_ptr(stops_ptr) || count == 0 {
        return E_INVALIDARG;
    }
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let mut stops = Vec::with_capacity((count as usize).min(4096));
    for i in 0..(count as usize).min(4096) {
        stops.push(unsafe { ptr::read_unaligned(stops_ptr.add(i)) });
    }
    stops.sort_by(|a, b| a.position.total_cmp(&b.position));
    let obj = alloc_d2d1_com(D2d1Payload::GradientStopCollection {
        factory,
        state: Arc::new(GradientStopCollectionState {
            stops,
            gamma,
            extend_mode,
        }),
    });
    unsafe { ptr::write_unaligned(pp_stops, obj.cast()) };
    S_OK
}

unsafe fn rt_create_linear_gradient_brush_impl(
    this: *mut c_void,
    lg_props: *const D2d1LinearGradientBrushProperties,
    brush_props: *const D2d1BrushProperties,
    stop_collection: *mut c_void,
    pp_brush: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_brush) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_brush, ptr::null_mut()) };
    if !is_valid_ptr(lg_props) {
        return E_POINTER;
    }
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let Some(D2d1Payload::GradientStopCollection { state: stops, .. }) =
        (unsafe { valid_d2d1_obj(stop_collection) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let lgp = unsafe { ptr::read_unaligned(lg_props) };
    let bp = if is_valid_ptr(brush_props) {
        unsafe { ptr::read_unaligned(brush_props) }
    } else {
        D2d1BrushProperties::default()
    };
    let brush = alloc_d2d1_com(D2d1Payload::LinearGradientBrush {
        factory,
        state: Arc::new(Mutex::new(LinearGradientBrushState {
            start: lgp.start_point,
            end: lgp.end_point,
            opacity: bp.opacity,
            transform: bp.transform,
            stops: Arc::clone(stops),
        })),
    });
    unsafe { ptr::write_unaligned(pp_brush, brush.cast()) };
    S_OK
}

unsafe fn rt_create_radial_gradient_brush_impl(
    this: *mut c_void,
    rg_props: *const D2d1RadialGradientBrushProperties,
    brush_props: *const D2d1BrushProperties,
    stop_collection: *mut c_void,
    pp_brush: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_brush) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_brush, ptr::null_mut()) };
    if !is_valid_ptr(rg_props) {
        return E_POINTER;
    }
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let Some(D2d1Payload::GradientStopCollection { state: stops, .. }) =
        (unsafe { valid_d2d1_obj(stop_collection) }).map(|o| &o.payload)
    else {
        return E_INVALIDARG;
    };
    let rgp = unsafe { ptr::read_unaligned(rg_props) };
    let bp = if is_valid_ptr(brush_props) {
        unsafe { ptr::read_unaligned(brush_props) }
    } else {
        D2d1BrushProperties::default()
    };
    let brush = alloc_d2d1_com(D2d1Payload::RadialGradientBrush {
        factory,
        state: Arc::new(Mutex::new(RadialGradientBrushState {
            center: rgp.center,
            origin_offset: rgp.gradient_origin_offset,
            radius_x: rgp.radius_x,
            radius_y: rgp.radius_y,
            opacity: bp.opacity,
            transform: bp.transform,
            stops: Arc::clone(stops),
        })),
    });
    unsafe { ptr::write_unaligned(pp_brush, brush.cast()) };
    S_OK
}

unsafe fn rt_create_compatible_rt_impl(
    this: *mut c_void,
    desired_size: *const D2d1SizeF,
    desired_pixel_size: *const D2d1SizeU,
    desired_format: *const D2d1PixelFormat,
    _options: u32,
    pp_rt: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_rt) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_rt, ptr::null_mut()) };
    let Some((factory, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let (pw, ph, pfmt, pdx, pdy) = {
        let g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = g
            .surface
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.width, s.height, s.format, s.dpi_x, s.dpi_y)
    };
    let fmt = if is_valid_ptr(desired_format) {
        let req = unsafe { ptr::read_unaligned(desired_format) };
        match resolve_pixel_format(req, pfmt) {
            Some(f) => f,
            None => return D2DERR_UNSUPPORTED_PIXEL_FORMAT,
        }
    } else {
        pfmt
    };
    let (w, h) = if is_valid_ptr(desired_pixel_size) {
        let ps = unsafe { ptr::read_unaligned(desired_pixel_size) };
        (ps.width, ps.height)
    } else if is_valid_ptr(desired_size) {
        let ds = unsafe { ptr::read_unaligned(desired_size) };
        (
            (ds.width * pdx / D2D1_DEFAULT_DPI).ceil().max(1.0) as u32,
            (ds.height * pdy / D2D1_DEFAULT_DPI).ceil().max(1.0) as u32,
        )
    } else {
        (pw, ph)
    };
    let Some(surf) = PixelSurface::new(w, h, fmt, pdx, pdy) else {
        return E_INVALIDARG;
    };
    let rt = alloc_d2d1_com(D2d1Payload::RenderTarget {
        factory,
        state: Arc::new(Mutex::new(RenderTargetState {
            kind: RenderTargetKind::Bitmap,
            hwnd: ptr::null_mut(),
            wic_bitmap: ptr::null_mut(),
            dxgi_target: None,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        })),
    });
    unsafe { ptr::write_unaligned(pp_rt, rt.cast()) };
    S_OK
}

unsafe fn rt_create_layer_impl(
    this: *mut c_void,
    size_ptr: *const D2d1SizeF,
    pp_layer: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_layer) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_layer, ptr::null_mut()) };
    let Some((factory, _)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let size = if is_valid_ptr(size_ptr) {
        let s = unsafe { ptr::read_unaligned(size_ptr) };
        if !s.width.is_finite() || !s.height.is_finite() || s.width < 0.0 || s.height < 0.0 {
            return E_INVALIDARG;
        }
        s
    } else {
        D2d1SizeF::default()
    };
    let layer = alloc_d2d1_com(D2d1Payload::Layer {
        factory,
        state: Arc::new(Mutex::new(LayerObjectState { size })),
    });
    unsafe { ptr::write_unaligned(pp_layer, layer.cast()) };
    S_OK
}

unsafe fn rt_create_mesh_impl(_this: *mut c_void, pp_mesh: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(pp_mesh) {
        unsafe { ptr::write_unaligned(pp_mesh, ptr::null_mut()) };
    }
    E_NOTIMPL
}

unsafe fn rt_draw_line_impl(
    this: *mut c_void,
    p0: D2d1Point2F,
    p1: D2d1Point2F,
    brush_ptr: *mut c_void,
    stroke_width: f32,
    stroke_style: *mut c_void,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    if !stroke_width.is_finite() || stroke_width < 0.0 {
        return;
    }
    let hw = (stroke_width.abs().max(0.5)) * 0.5;
    let style = snapshot_stroke_style(stroke_style);
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let clip = g.active_clip();
    let d0 = m.transform_point(p0);
    let d1 = m.transform_point(p1);
    let scale = (m.m11.hypot(m.m12)).max(m.m21.hypot(m.m22)).max(1.0);
    let pad = hw * scale * 2.0 + 2.0;
    let x0 = ((d0.x.min(d1.x) - pad).floor() as i64).clamp(clip.0 as i64, clip.2 as i64) as u32;
    let y0 = ((d0.y.min(d1.y) - pad).floor() as i64).clamp(clip.1 as i64, clip.3 as i64) as u32;
    let x1 = ((d0.x.max(d1.x) + pad).ceil() as i64).clamp(clip.0 as i64, clip.2 as i64) as u32;
    let y1 = ((d0.y.max(d1.y) + pad).ceil() as i64).clamp(clip.1 as i64, clip.3 as i64) as u32;
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref st) = style {
        let mut segs = Vec::new();
        let mut joints = Vec::new();
        build_dash_geometry(&[p0, p1], false, stroke_width, st, &mut segs, &mut joints);
        rasterize_styled_stroke(
            &mut surf,
            (x0, y0, x1, y1),
            &inv,
            &brush,
            hw,
            antialiased,
            wpp,
            &segs,
            &joints,
            st.props.line_join,
            st.props.miter_limit,
        );
        return;
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = dist_to_segment(wp, p0, p1) - hw;
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_draw_rect_impl(
    this: *mut c_void,
    rect_ptr: *const D2d1RectF,
    brush_ptr: *mut c_void,
    stroke_width: f32,
    stroke_style: *mut c_void,
) {
    if !is_valid_ptr(rect_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let r = unsafe { ptr::read_unaligned(rect_ptr) };
    if !stroke_width.is_finite() || stroke_width < 0.0 {
        return;
    }
    let hw = (stroke_width.abs().max(0.5)) * 0.5;
    let style = snapshot_stroke_style(stroke_style);
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let pad =
        hw * style.as_ref().map_or(1.0, |s| {
            if s.props.miter_limit.is_finite() {
                s.props.miter_limit.clamp(1.0, 16.0)
            } else {
                1.0
            }
        }) + 2.0;
    let expanded = D2d1RectF {
        left: r.left - pad,
        top: r.top - pad,
        right: r.right + pad,
        bottom: r.bottom + pad,
    };
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&expanded);
    let corners = flatten_rect_points(&r);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref st) = style {
        let mut segs = Vec::new();
        let mut joints = Vec::new();
        build_dash_geometry(&corners, true, stroke_width, st, &mut segs, &mut joints);
        rasterize_styled_stroke(
            &mut surf,
            (x0, y0, x1, y1),
            &inv,
            &brush,
            hw,
            antialiased,
            wpp,
            &segs,
            &joints,
            st.props.line_join,
            st.props.miter_limit,
        );
        return;
    }
    let edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ];
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            if edges.iter().any(|&(a, b)| dist_to_segment(wp, a, b) <= hw) {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_fill_rect_impl(this: *mut c_void, rect_ptr: *const D2d1RectF, brush_ptr: *mut c_void) {
    if !is_valid_ptr(rect_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let r = unsafe { ptr::read_unaligned(rect_ptr) };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&r);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            if wp.x >= r.left && wp.x <= r.right && wp.y >= r.top && wp.y <= r.bottom {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_draw_rrect_impl(
    this: *mut c_void,
    rr_ptr: *const D2d1RoundedRect,
    brush_ptr: *mut c_void,
    stroke_width: f32,
    stroke_style: *mut c_void,
) {
    if !is_valid_ptr(rr_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let rr = unsafe { ptr::read_unaligned(rr_ptr) };
    if !stroke_width.is_finite() || stroke_width < 0.0 {
        return;
    }
    let hw = (stroke_width.abs().max(0.5)) * 0.5;
    let style = snapshot_stroke_style(stroke_style);
    let pad = hw * 2.0 + 2.0;
    let expanded = D2d1RectF {
        left: rr.rect.left - pad,
        top: rr.rect.top - pad,
        right: rr.rect.right + pad,
        bottom: rr.rect.bottom + pad,
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&expanded);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref st) = style {
        if st.props.dash_style != D2D1_DASH_STYLE_SOLID {
            let pts = flatten_rounded_rect_points(&rr);
            let mut segs = Vec::new();
            let mut joints = Vec::new();
            build_dash_geometry(&pts, true, stroke_width, st, &mut segs, &mut joints);
            rasterize_styled_stroke(
                &mut surf,
                (x0, y0, x1, y1),
                &inv,
                &brush,
                hw,
                antialiased,
                wpp,
                &segs,
                &joints,
                st.props.line_join,
                st.props.miter_limit,
            );
            return;
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = rounded_rect_sdf(wp, &rr).abs() - hw;
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_fill_rrect_impl(
    this: *mut c_void,
    rr_ptr: *const D2d1RoundedRect,
    brush_ptr: *mut c_void,
) {
    if !is_valid_ptr(rr_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let rr = unsafe { ptr::read_unaligned(rr_ptr) };
    let expanded = D2d1RectF {
        left: rr.rect.left - 1.0,
        top: rr.rect.top - 1.0,
        right: rr.rect.right + 1.0,
        bottom: rr.rect.bottom + 1.0,
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&expanded);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = rounded_rect_sdf(wp, &rr);
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_draw_ellipse_impl(
    this: *mut c_void,
    e_ptr: *const D2d1Ellipse,
    brush_ptr: *mut c_void,
    stroke_width: f32,
    stroke_style: *mut c_void,
) {
    if !is_valid_ptr(e_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let e = unsafe { ptr::read_unaligned(e_ptr) };
    if !stroke_width.is_finite() || stroke_width < 0.0 {
        return;
    }
    let hw = (stroke_width.abs().max(0.5)) * 0.5;
    let style = snapshot_stroke_style(stroke_style);
    let pad = hw * 2.0 + 2.0;
    let expanded = D2d1RectF {
        left: e.point.x - e.radius_x.abs() - pad,
        top: e.point.y - e.radius_y.abs() - pad,
        right: e.point.x + e.radius_x.abs() + pad,
        bottom: e.point.y + e.radius_y.abs() + pad,
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&expanded);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref st) = style {
        if st.props.dash_style != D2D1_DASH_STYLE_SOLID {
            let pts = flatten_ellipse_points(&e);
            let mut segs = Vec::new();
            let mut joints = Vec::new();
            build_dash_geometry(&pts, true, stroke_width, st, &mut segs, &mut joints);
            rasterize_styled_stroke(
                &mut surf,
                (x0, y0, x1, y1),
                &inv,
                &brush,
                hw,
                antialiased,
                wpp,
                &segs,
                &joints,
                st.props.line_join,
                st.props.miter_limit,
            );
            return;
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = ellipse_sdf(wp, &e).abs() - hw;
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_fill_ellipse_impl(
    this: *mut c_void,
    e_ptr: *const D2d1Ellipse,
    brush_ptr: *mut c_void,
) {
    if !is_valid_ptr(e_ptr) {
        return;
    }
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let e = unsafe { ptr::read_unaligned(e_ptr) };
    let r = D2d1RectF {
        left: e.point.x - e.radius_x.abs() - 1.0,
        top: e.point.y - e.radius_y.abs() - 1.0,
        right: e.point.x + e.radius_x.abs() + 1.0,
        bottom: e.point.y + e.radius_y.abs() + 1.0,
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&r);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            if antialiased {
                let d = ellipse_sdf(wp, &e);
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if ellipse_contains(wp, &e) {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_draw_geometry_impl(
    this: *mut c_void,
    geo_ptr: *mut c_void,
    brush_ptr: *mut c_void,
    stroke_width: f32,
    stroke_style: *mut c_void,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(geo) = geometry_data(geo_ptr) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    if !stroke_width.is_finite() || stroke_width < 0.0 {
        return;
    }
    let hw = (stroke_width.abs().max(0.5)) * 0.5;
    let style = snapshot_stroke_style(stroke_style);
    let (_, world_figs) = flatten_geometry(&geo, &D2d1Matrix3x2F::identity());
    let mut bounds = figures_bounds(&world_figs);
    let pad =
        hw * style.as_ref().map_or(1.0, |s| {
            if s.props.miter_limit.is_finite() {
                s.props.miter_limit.clamp(1.0, 16.0)
            } else {
                1.0
            }
        }) + 2.0;
    bounds.left -= pad;
    bounds.top -= pad;
    bounds.right += pad;
    bounds.bottom += pad;
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let wpp = world_per_device_pixel(&inv);
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&bounds);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref st) = style {
        let mut segs = Vec::new();
        let mut joints = Vec::new();
        for fig in &world_figs {
            build_dash_geometry(
                &fig.points,
                fig.closed,
                stroke_width,
                st,
                &mut segs,
                &mut joints,
            );
        }
        rasterize_styled_stroke(
            &mut surf,
            (x0, y0, x1, y1),
            &inv,
            &brush,
            hw,
            antialiased,
            wpp,
            &segs,
            &joints,
            st.props.line_join,
            st.props.miter_limit,
        );
        return;
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            let d = min_dist_to_stroke(wp, &world_figs) - hw;
            if antialiased {
                let cov = (0.5 - d / wpp).clamp(0.0, 1.0);
                if cov > 0.0 {
                    surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), cov);
                }
            } else if d <= 0.0 {
                surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), 1.0);
            }
        }
    }
}

unsafe fn rt_fill_geometry_impl(
    this: *mut c_void,
    geo_ptr: *mut c_void,
    brush_ptr: *mut c_void,
    _opacity_brush: *mut c_void,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(geo) = geometry_data(geo_ptr) else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let antialiased = g.antialias_mode == 0;
    let (fill_mode, dev_figs) = flatten_geometry(&geo, &m);
    let dev_bounds = figures_bounds(&dev_figs);
    let active = g.active_clip();
    let x0 = (dev_bounds.left.floor() as i64).clamp(active.0 as i64, active.2 as i64) as u32;
    let y0 = (dev_bounds.top.floor() as i64).clamp(active.1 as i64, active.3 as i64) as u32;
    let x1 = (dev_bounds.right.ceil() as i64).clamp(active.0 as i64, active.2 as i64) as u32;
    let y1 = (dev_bounds.bottom.ceil() as i64).clamp(active.1 as i64, active.3 as i64) as u32;
    let edges = build_scan_edges(&dev_figs);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    rasterize_fill_scanline(
        &mut surf,
        &edges,
        fill_mode,
        (x0, y0, x1.max(x0), y1.max(y0)),
        &inv,
        &brush,
        antialiased,
    );
}

unsafe fn rt_fill_mesh_impl(_this: *mut c_void, _mesh: *mut c_void, _brush: *mut c_void) {}

unsafe fn rt_fill_opacity_mask_impl(
    this: *mut c_void,
    mask_ptr: *mut c_void,
    brush_ptr: *mut c_void,
    _content: u32,
    dst_ptr: *const D2d1RectF,
    src_ptr: *const D2d1RectF,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(D2d1Payload::Bitmap {
        surface: mask_surface,
        ..
    }) = (unsafe { valid_d2d1_obj(mask_ptr) }).map(|o| &o.payload)
    else {
        return;
    };
    let Some(brush) = snapshot_brush(brush_ptr) else {
        return;
    };
    let mask_surf = mask_surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if mask_surf.width == 0 || mask_surf.height == 0 {
        return;
    }
    let dpi_x = if mask_surf.dpi_x.is_finite() && mask_surf.dpi_x > 0.0 {
        mask_surf.dpi_x
    } else {
        D2D1_DEFAULT_DPI
    };
    let dpi_y = if mask_surf.dpi_y.is_finite() && mask_surf.dpi_y > 0.0 {
        mask_surf.dpi_y
    } else {
        D2D1_DEFAULT_DPI
    };
    let dip_w = (mask_surf.width as f32) * D2D1_DEFAULT_DPI / dpi_x;
    let dip_h = (mask_surf.height as f32) * D2D1_DEFAULT_DPI / dpi_y;
    let sr = if is_valid_ptr(src_ptr) {
        unsafe { ptr::read_unaligned(src_ptr) }
    } else {
        D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: dip_w,
            bottom: dip_h,
        }
    };
    if !sr.left.is_finite()
        || !sr.top.is_finite()
        || !sr.right.is_finite()
        || !sr.bottom.is_finite()
        || sr.right <= sr.left
        || sr.bottom <= sr.top
    {
        return;
    }
    let dr = if is_valid_ptr(dst_ptr) {
        unsafe { ptr::read_unaligned(dst_ptr) }
    } else {
        D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: (sr.right - sr.left).max(0.0),
            bottom: (sr.bottom - sr.top).max(0.0),
        }
    };
    if !dr.left.is_finite()
        || !dr.top.is_finite()
        || !dr.right.is_finite()
        || !dr.bottom.is_finite()
    {
        return;
    }
    let dw = dr.right - dr.left;
    let dh = dr.bottom - dr.top;
    if dw <= 1e-6 || dh <= 1e-6 {
        return;
    }
    let sx_scale = dpi_x / D2D1_DEFAULT_DPI;
    let sy_scale = dpi_y / D2D1_DEFAULT_DPI;
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&dr);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut dst_surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            if wp.x < dr.left || wp.x > dr.right || wp.y < dr.top || wp.y > dr.bottom {
                continue;
            }
            let tx = (wp.x - dr.left) / dw;
            let ty = (wp.y - dr.top) / dh;
            let su = (sr.left + tx * (sr.right - sr.left)) * sx_scale;
            let sv = (sr.top + ty * (sr.bottom - sr.top)) * sy_scale;
            let mask_alpha = mask_surf.sample_premul_linear(su, sv)[3].clamp(0.0, 1.0);
            if mask_alpha <= 0.0 {
                continue;
            }
            dst_surf.blend_pixel_premul_cov(x, y, brush.sample_world_premul(wp), mask_alpha);
        }
    }
}

unsafe fn rt_draw_bitmap_impl(
    this: *mut c_void,
    bmp_ptr: *mut c_void,
    dst_ptr: *const D2d1RectF,
    opacity: f32,
    interp_mode: u32,
    src_ptr: *const D2d1RectF,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(D2d1Payload::Bitmap {
        surface: bmp_surface,
        ..
    }) = (unsafe { valid_d2d1_obj(bmp_ptr) }).map(|o| &o.payload)
    else {
        return;
    };
    let op = if opacity.is_finite() {
        opacity.clamp(0.0, 1.0)
    } else {
        return;
    };
    if op <= 0.0 {
        return;
    }
    let src_surf = bmp_surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if src_surf.width == 0 || src_surf.height == 0 {
        return;
    }
    let dpi_x = if src_surf.dpi_x.is_finite() && src_surf.dpi_x > 0.0 {
        src_surf.dpi_x
    } else {
        D2D1_DEFAULT_DPI
    };
    let dpi_y = if src_surf.dpi_y.is_finite() && src_surf.dpi_y > 0.0 {
        src_surf.dpi_y
    } else {
        D2D1_DEFAULT_DPI
    };
    let dip_w = (src_surf.width as f32) * D2D1_DEFAULT_DPI / dpi_x;
    let dip_h = (src_surf.height as f32) * D2D1_DEFAULT_DPI / dpi_y;
    let sr = if is_valid_ptr(src_ptr) {
        unsafe { ptr::read_unaligned(src_ptr) }
    } else {
        D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: dip_w,
            bottom: dip_h,
        }
    };
    if !sr.left.is_finite()
        || !sr.top.is_finite()
        || !sr.right.is_finite()
        || !sr.bottom.is_finite()
        || sr.right <= sr.left
        || sr.bottom <= sr.top
    {
        return;
    }
    let dr = if is_valid_ptr(dst_ptr) {
        unsafe { ptr::read_unaligned(dst_ptr) }
    } else {
        D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: (sr.right - sr.left).max(0.0),
            bottom: (sr.bottom - sr.top).max(0.0),
        }
    };
    if !dr.left.is_finite()
        || !dr.top.is_finite()
        || !dr.right.is_finite()
        || !dr.bottom.is_finite()
    {
        return;
    }
    let dw = dr.right - dr.left;
    let dh = dr.bottom - dr.top;
    if dw <= 1e-6 || dh <= 1e-6 {
        return;
    }
    let sx_scale = dpi_x / D2D1_DEFAULT_DPI;
    let sy_scale = dpi_y / D2D1_DEFAULT_DPI;
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = g.world_to_device();
    let Some(inv) = m.invert() else { return };
    let (x0, y0, x1, y1) = g.transformed_clip_bounds(&dr);
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut dst_surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for y in y0..y1 {
        for x in x0..x1 {
            let wp = inv.transform_point(D2d1Point2F {
                x: x as f32 + 0.5,
                y: y as f32 + 0.5,
            });
            if wp.x < dr.left || wp.x > dr.right || wp.y < dr.top || wp.y > dr.bottom {
                continue;
            }
            let tx = (wp.x - dr.left) / dw;
            let ty = (wp.y - dr.top) / dh;
            let su = (sr.left + tx * (sr.right - sr.left)) * sx_scale;
            let sv = (sr.top + ty * (sr.bottom - sr.top)) * sy_scale;
            let [pr, pg, pb, a] = if interp_mode == D2D1_BITMAP_INTERPOLATION_MODE_LINEAR {
                src_surf.sample_premul_linear(su, sv)
            } else {
                src_surf.sample_premul_nearest(su, sv)
            };
            dst_surf.blend_pixel_premul(x, y, pr * op, pg * op, pb * op, a * op);
        }
    }
}

fn composite_extracted_glyph_runs(
    state: &Arc<Mutex<RenderTargetState>>,
    brush: &BrushSnapshot,
    runs: &[crate::dwrite_com::ExtractedGlyphRun],
    decorations: &[crate::dwrite_com::ExtractedTextDecoration],
    clip_rect: Option<D2d1RectF>,
) {
    if runs.is_empty() && decorations.is_empty() {
        return;
    }
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let w2d = g.world_to_device();
    let inv = w2d.invert();
    let (mut cx0, mut cy0, mut cx1, mut cy1) = g.active_clip();
    if let Some(lr) = clip_rect {
        if lr.left.is_finite()
            && lr.top.is_finite()
            && lr.right.is_finite()
            && lr.bottom.is_finite()
        {
            let cb = g.transformed_clip_bounds(&lr);
            cx0 = cx0.max(cb.0);
            cy0 = cy0.max(cb.1);
            cx1 = cx1.min(cb.2);
            cy1 = cy1.min(cb.3);
        }
    }
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut effect_cache: Vec<(usize, Option<BrushSnapshot>)> = Vec::new();
    let resolve_brush = |cache: &mut Vec<(usize, Option<BrushSnapshot>)>,
                         eff: Option<usize>|
     -> Option<BrushSnapshot> {
        let ptr_addr = eff?;
        if let Some((_, cached)) = cache.iter().find(|(k, _)| *k == ptr_addr) {
            return cached.clone();
        }
        let snap = snapshot_brush(ptr_addr as *mut c_void);
        cache.push((ptr_addr, snap.clone()));
        snap
    };

    for run in runs {
        if !run.font_em_size.is_finite() || run.font_em_size <= 0.0 {
            continue;
        }
        let eff_brush = resolve_brush(&mut effect_cache, run.drawing_effect);
        let active_brush = eff_brush.as_ref().unwrap_or(brush);
        let scale = run.font_em_size / f32::from(run.font.units_per_em);
        let mut pen_x = run.baseline_x;
        let base_y = run.baseline_y;

        for (i, &gid) in run.glyph_indices.iter().enumerate() {
            let adv = run
                .glyph_advances
                .get(i)
                .copied()
                .unwrap_or_else(|| f32::from(run.font.h_metric(gid).0) * scale);
            let off = run.glyph_offsets.get(i).copied().unwrap_or_default();
            let fallback_ch = run.fallback_chars.get(i).copied().flatten();
            let outline = run.font.glyph_outline(gid, fallback_ch);
            if !outline.is_empty() {
                let (lm11, lm12, lm21, lm22, wx, wy) = if !run.is_sideways {
                    (
                        scale,
                        0.0,
                        if run.oblique_sim { scale * 0.25 } else { 0.0 },
                        -scale,
                        pen_x + off.advance_offset,
                        base_y - off.ascender_offset,
                    )
                } else {
                    (
                        0.0,
                        scale,
                        scale,
                        0.0,
                        pen_x + off.ascender_offset,
                        base_y + off.advance_offset,
                    )
                };
                let full = crate::dwrite_com::glyph::GlyphTransform {
                    m11: lm11 * w2d.m11 + lm12 * w2d.m21,
                    m12: lm11 * w2d.m12 + lm12 * w2d.m22,
                    m21: lm21 * w2d.m11 + lm22 * w2d.m21,
                    m22: lm21 * w2d.m12 + lm22 * w2d.m22,
                    dx: wx * w2d.m11 + wy * w2d.m21 + w2d.dx,
                    dy: wx * w2d.m12 + wy * w2d.m22 + w2d.dy,
                };
                let bmp = crate::dwrite_com::glyph::rasterize_outline_matrix(&outline, full);
                if !bmp.is_empty() {
                    let bw = bmp.width as usize;
                    let bh = bmp.height as usize;
                    for py in 0..bh {
                        let dy = bmp.offset_y + py as i32;
                        if dy < cy0 as i32 || dy >= cy1 as i32 {
                            continue;
                        }
                        let row = &bmp.alpha[py * bw..(py + 1) * bw];
                        for (px, &cov) in row.iter().enumerate() {
                            if cov == 0 {
                                continue;
                            }
                            let dx = bmp.offset_x + px as i32;
                            if dx < cx0 as i32 || dx >= cx1 as i32 {
                                continue;
                            }
                            let wp = if let Some(inv_m) = inv {
                                inv_m.transform_point(D2d1Point2F {
                                    x: dx as f32 + 0.5,
                                    y: dy as f32 + 0.5,
                                })
                            } else {
                                D2d1Point2F {
                                    x: dx as f32 + 0.5,
                                    y: dy as f32 + 0.5,
                                }
                            };
                            if let Some(lr) = clip_rect {
                                if wp.x < lr.left
                                    || wp.x > lr.right
                                    || wp.y < lr.top
                                    || wp.y > lr.bottom
                                {
                                    continue;
                                }
                            }
                            surf.blend_pixel_premul_cov(
                                dx as u32,
                                dy as u32,
                                active_brush.sample_world_premul(wp),
                                f32::from(cov) / 255.0,
                            );
                        }
                    }
                }
            }
            pen_x += adv;
        }
    }

    if !decorations.is_empty() {
        if let Some(inv_m) = inv {
            for dec in decorations {
                let eff_brush = resolve_brush(&mut effect_cache, dec.drawing_effect);
                let active_brush = eff_brush.as_ref().unwrap_or(brush);
                let r = D2d1RectF {
                    left: dec.x,
                    top: dec.y,
                    right: dec.x + dec.width,
                    bottom: dec.y + dec.thickness,
                };
                if r.left >= r.right || r.top >= r.bottom {
                    continue;
                }
                let corners = [
                    w2d.transform_point(D2d1Point2F {
                        x: r.left,
                        y: r.top,
                    }),
                    w2d.transform_point(D2d1Point2F {
                        x: r.right,
                        y: r.top,
                    }),
                    w2d.transform_point(D2d1Point2F {
                        x: r.right,
                        y: r.bottom,
                    }),
                    w2d.transform_point(D2d1Point2F {
                        x: r.left,
                        y: r.bottom,
                    }),
                ];
                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for c in corners {
                    min_x = min_x.min(c.x);
                    min_y = min_y.min(c.y);
                    max_x = max_x.max(c.x);
                    max_y = max_y.max(c.y);
                }
                let x0 = (min_x.floor() as i64).clamp(cx0 as i64, cx1 as i64) as u32;
                let y0 = (min_y.floor() as i64).clamp(cy0 as i64, cy1 as i64) as u32;
                let x1 = (max_x.ceil() as i64).clamp(cx0 as i64, cx1 as i64) as u32;
                let y1 = (max_y.ceil() as i64).clamp(cy0 as i64, cy1 as i64) as u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let wp = inv_m.transform_point(D2d1Point2F {
                            x: x as f32 + 0.5,
                            y: y as f32 + 0.5,
                        });
                        if wp.x < r.left || wp.x > r.right || wp.y < r.top || wp.y > r.bottom {
                            continue;
                        }
                        if let Some(lr) = clip_rect {
                            if wp.x < lr.left
                                || wp.x > lr.right
                                || wp.y < lr.top
                                || wp.y > lr.bottom
                            {
                                continue;
                            }
                        }
                        surf.blend_pixel_premul_cov(
                            x,
                            y,
                            active_brush.sample_world_premul(wp),
                            1.0,
                        );
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn rt_draw_text_impl(
    this: *mut c_void,
    string: *const u16,
    string_len: u32,
    text_format: *mut c_void,
    layout_rect: *const D2d1RectF,
    brush: *mut c_void,
    options: u32,
    _measuring_mode: u32,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    if string_len == 0 {
        return;
    }
    if !is_valid_ptr(string) || !is_valid_ptr(layout_rect) || !is_valid_mut_ptr(text_format) {
        return;
    }
    let Some(brush_snap) = snapshot_brush(brush) else {
        return;
    };
    let lr = unsafe { ptr::read_unaligned(layout_rect) };
    let capped_len = (string_len as usize).min(D2D1_MAX_TEXT_LEN);
    let mut text_utf16 = Vec::with_capacity(capped_len);
    for i in 0..capped_len {
        text_utf16.push(unsafe { ptr::read_unaligned(string.add(i)) });
    }
    let max_w = (lr.right - lr.left).max(0.0);
    let max_h = (lr.bottom - lr.top).max(0.0);
    let Some(layout) = (unsafe {
        crate::dwrite_com::layout_text_format_runs(
            text_format,
            &text_utf16,
            lr.left,
            lr.top,
            max_w,
            max_h,
        )
    }) else {
        return;
    };
    let clip_rect = ((options & D2D1_DRAW_TEXT_OPTIONS_CLIP) != 0).then_some(lr);
    composite_extracted_glyph_runs(
        &state,
        &brush_snap,
        &layout.runs,
        &layout.decorations,
        clip_rect,
    );
}

unsafe fn rt_draw_text_layout_impl(
    this: *mut c_void,
    origin: D2d1Point2F,
    text_layout: *mut c_void,
    brush: *mut c_void,
    options: u32,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    if !is_valid_mut_ptr(text_layout) {
        return;
    }
    let Some(brush_snap) = snapshot_brush(brush) else {
        return;
    };
    let Some(layout) =
        (unsafe { crate::dwrite_com::extract_text_layout_runs(text_layout, origin.x, origin.y) })
    else {
        return;
    };
    let clip_rect = if (options & D2D1_DRAW_TEXT_OPTIONS_CLIP) != 0 {
        let vtbl = unsafe { *text_layout.cast::<*const *const c_void>() };
        if is_valid_ptr(vtbl) {
            #[cfg(target_arch = "x86_64")]
            type FnGetF32 = unsafe extern "win64" fn(*mut c_void) -> f32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetF32 = unsafe extern "system" fn(*mut c_void) -> f32;
            let get_max_w: FnGetF32 = unsafe { std::mem::transmute_copy(&*vtbl.add(42)) };
            let get_max_h: FnGetF32 = unsafe { std::mem::transmute_copy(&*vtbl.add(43)) };
            let mw = unsafe { get_max_w(text_layout) };
            let mh = unsafe { get_max_h(text_layout) };
            (mw.is_finite() || mh.is_finite()).then_some(D2d1RectF {
                left: origin.x,
                top: origin.y,
                right: if mw.is_finite() {
                    origin.x + mw.max(0.0)
                } else {
                    f32::INFINITY
                },
                bottom: if mh.is_finite() {
                    origin.y + mh.max(0.0)
                } else {
                    f32::INFINITY
                },
            })
        } else {
            None
        }
    } else {
        None
    };
    composite_extracted_glyph_runs(
        &state,
        &brush_snap,
        &layout.runs,
        &layout.decorations,
        clip_rect,
    );
}

unsafe fn rt_draw_glyph_run_impl(
    this: *mut c_void,
    baseline_origin: D2d1Point2F,
    glyph_run: *const c_void,
    brush: *mut c_void,
    _measuring_mode: u32,
) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    if !is_valid_ptr(glyph_run) {
        return;
    }
    let Some(brush_snap) = snapshot_brush(brush) else {
        return;
    };
    let gr = unsafe { ptr::read_unaligned(glyph_run.cast::<crate::dwrite_com::DwriteGlyphRun>()) };
    if gr.glyph_count == 0 || gr.glyph_count as usize > D2D1_MAX_GLYPHS_PER_RUN {
        return;
    }
    if !is_valid_ptr(gr.glyph_indices) {
        return;
    }
    let Some(font) = (unsafe { crate::dwrite_com::font_face_sfnt(gr.font_face) }) else {
        return;
    };
    let count = gr.glyph_count as usize;
    let scale = gr.font_em_size / f32::from(font.units_per_em);
    let mut indices = Vec::with_capacity(count);
    let mut advances = Vec::with_capacity(count);
    let mut offsets = Vec::with_capacity(count);
    let mut fallback_chars = Vec::with_capacity(count);
    let is_rtl = (gr.bidi_level & 1) != 0;
    let mut start_x = baseline_origin.x;

    for i in 0..count {
        let gid = unsafe { ptr::read_unaligned(gr.glyph_indices.add(i)) };
        let adv = if is_valid_ptr(gr.glyph_advances) {
            unsafe { ptr::read_unaligned(gr.glyph_advances.add(i)) }
        } else {
            f32::from(font.h_metric(gid).0) * scale
        };
        let off = if is_valid_ptr(gr.glyph_offsets) {
            unsafe { ptr::read_unaligned(gr.glyph_offsets.add(i)) }
        } else {
            crate::dwrite_com::DwriteGlyphOffset::default()
        };
        if is_rtl {
            start_x -= adv;
        }
        indices.push(gid);
        advances.push(adv);
        offsets.push(off);
        fallback_chars.push(None);
    }

    let oblique_sim =
        (unsafe { crate::dwrite_com::font_face_simulations(gr.font_face) } & 0x0002) != 0;
    let run = crate::dwrite_com::ExtractedGlyphRun {
        font,
        font_em_size: gr.font_em_size,
        baseline_x: start_x,
        baseline_y: baseline_origin.y,
        glyph_indices: indices,
        glyph_advances: advances,
        glyph_offsets: offsets,
        fallback_chars,
        is_sideways: gr.is_sideways != 0,
        oblique_sim,
        drawing_effect: None,
    };
    composite_extracted_glyph_runs(&state, &brush_snap, &[run], &[], None);
}

unsafe fn rt_set_transform_impl(this: *mut c_void, transform: *const D2d1Matrix3x2F) {
    if !is_valid_ptr(transform) {
        return;
    }
    if let Some((_, state)) = rt_parts(this) {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .transform = unsafe { ptr::read_unaligned(transform) };
    }
}

unsafe fn rt_get_transform_impl(this: *mut c_void, out: *mut D2d1Matrix3x2F) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    let m = match rt_parts(this) {
        Some((_, state)) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transform
        }
        None => D2d1Matrix3x2F::identity(),
    };
    unsafe { ptr::write_unaligned(out, m) };
}

unsafe fn rt_set_aa_impl(this: *mut c_void, mode: u32) {
    if let Some((_, state)) = rt_parts(this) {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .antialias_mode = mode;
    }
}

unsafe fn rt_get_aa_impl(this: *mut c_void) -> u32 {
    match rt_parts(this) {
        Some((_, state)) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .antialias_mode
        }
        None => 0,
    }
}

unsafe fn rt_set_text_aa_impl(this: *mut c_void, mode: u32) {
    if let Some((_, state)) = rt_parts(this) {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .text_antialias_mode = mode;
    }
}

unsafe fn rt_get_text_aa_impl(this: *mut c_void) -> u32 {
    match rt_parts(this) {
        Some((_, state)) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .text_antialias_mode
        }
        None => 0,
    }
}

unsafe fn rt_set_trp_impl(this: *mut c_void, trp: *mut c_void) {
    if let Some((_, state)) = rt_parts(this) {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_valid_mut_ptr(trp) {
            unsafe { com_add_ref_raw(trp) };
        }
        let old = g.text_rendering_params;
        g.text_rendering_params = trp;
        if is_valid_mut_ptr(old) {
            unsafe { com_release_raw(old) };
        }
    }
}

unsafe fn rt_get_trp_impl(this: *mut c_void, out: *mut *mut c_void) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
    if let Some((_, state)) = rt_parts(this) {
        let p = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .text_rendering_params;
        if is_valid_mut_ptr(p) {
            unsafe { com_add_ref_raw(p) };
            unsafe { ptr::write_unaligned(out, p) };
        }
    }
}

unsafe fn rt_set_tags_impl(this: *mut c_void, tag1: u64, tag2: u64) {
    if let Some((_, state)) = rt_parts(this) {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.tag1 = tag1;
        g.tag2 = tag2;
    }
}

unsafe fn rt_get_tags_impl(this: *mut c_void, tag1: *mut u64, tag2: *mut u64) {
    let (t1, t2) = match rt_parts(this) {
        Some((_, state)) => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (g.tag1, g.tag2)
        }
        None => (0, 0),
    };
    if is_valid_mut_ptr(tag1) {
        unsafe { ptr::write_unaligned(tag1, t1) };
    }
    if is_valid_mut_ptr(tag2) {
        unsafe { ptr::write_unaligned(tag2, t2) };
    }
}

unsafe fn rt_push_layer_impl(this: *mut c_void, params_ptr: *const c_void, layer_ptr: *mut c_void) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    if !is_valid_ptr(params_ptr) {
        return;
    }
    if !layer_ptr.is_null() {
        let valid_layer = matches!(
            (unsafe { valid_d2d1_obj(layer_ptr) }).map(|o| &o.payload),
            Some(D2d1Payload::Layer { .. })
        );
        if !valid_layer {
            return;
        }
    }
    let params = unsafe { ptr::read_unaligned(params_ptr.cast::<D2d1LayerParameters>()) };
    let opacity = if params.opacity.is_finite() {
        params.opacity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let geometric_mask = if params.geometric_mask.is_null() {
        None
    } else {
        geometry_data(params.geometric_mask)
    };
    let opacity_brush = if params.opacity_brush.is_null() {
        None
    } else {
        snapshot_brush(params.opacity_brush)
    };
    let mask_antialiased = params.mask_antialias_mode == D2D1_ANTIALIAS_MODE_PER_PRIMITIVE;

    let mut g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.layer_stack.len() >= D2D1_MAX_LAYER_DEPTH {
        g.layer_overflow_depth = g.layer_overflow_depth.saturating_add(1);
        return;
    }

    let bounds = g.transformed_layer_bounds(&params.content_bounds);
    let w2d = g.world_to_device();
    let inv_world_to_device = w2d.invert().unwrap_or_else(D2d1Matrix3x2F::identity);
    let mask_tx = if params.mask_transform.m11.is_finite()
        && params.mask_transform.m12.is_finite()
        && params.mask_transform.m21.is_finite()
        && params.mask_transform.m22.is_finite()
        && params.mask_transform.dx.is_finite()
        && params.mask_transform.dy.is_finite()
    {
        params.mask_transform
    } else {
        D2d1Matrix3x2F::identity()
    };
    let mask_to_device = mask_tx.multiply(&w2d);

    let lw = bounds.2.saturating_sub(bounds.0);
    let lh = bounds.3.saturating_sub(bounds.1);
    let layer_surface = if lw > 0 && lh > 0 {
        let (fmt_code, dpi_x, dpi_y) = {
            let s = g
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (s.format.format, s.dpi_x, s.dpi_y)
        };
        let layer_fmt = D2d1PixelFormat {
            format: fmt_code,
            alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        };
        let byte_len = (lw as usize)
            .checked_mul(lh as usize)
            .and_then(|px| px.checked_mul(4));
        if byte_len.is_some_and(|n| n <= D2D1_MAX_LAYER_BYTES) {
            PixelSurface::new_at_origin(bounds.0, bounds.1, lw, lh, layer_fmt, dpi_x, dpi_y)
                .map(|surf| Arc::new(Mutex::new(surf)))
        } else {
            None
        }
    } else {
        None
    };

    let saved_clip_len = g.clip_stack.len();
    let saved_clip_overflow = g.clip_overflow_depth;
    g.layer_stack.push(LayerFrame {
        bounds: if layer_surface.is_some() {
            bounds
        } else {
            (bounds.0, bounds.1, bounds.0, bounds.1)
        },
        surface: layer_surface,
        opacity,
        geometric_mask,
        mask_to_device,
        mask_antialiased,
        opacity_brush,
        inv_world_to_device,
        saved_clip_len,
        saved_clip_overflow,
    });
}

unsafe fn rt_pop_layer_impl(this: *mut c_void) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let (frame, parent_surf_opt) = {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.layer_overflow_depth > 0 {
            g.layer_overflow_depth -= 1;
            return;
        }
        let Some(frame) = g.layer_stack.pop() else {
            return;
        };
        g.clip_stack.truncate(frame.saved_clip_len);
        g.clip_overflow_depth = frame.saved_clip_overflow;
        (frame, g.active_surface())
    };

    let (Some(layer_surf_arc), Some(parent_surf_arc)) = (frame.surface, parent_surf_opt) else {
        return;
    };
    if frame.opacity <= 0.0 {
        return;
    }

    let (lx0, ly0, lx1, ly1) = frame.bounds;
    let lw = lx1.saturating_sub(lx0) as usize;
    let lh = ly1.saturating_sub(ly0) as usize;
    if lw == 0 || lh == 0 {
        return;
    }

    let mask_cov = frame.geometric_mask.as_ref().map(|geo| {
        let (fill_mode, dev_figs) = flatten_geometry(geo, &frame.mask_to_device);
        let edges = build_scan_edges(&dev_figs);
        rasterize_mask_coverage(&edges, fill_mode, frame.bounds, frame.mask_antialiased)
    });

    let layer_surf = layer_surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut parent_surf = parent_surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    for row in 0..lh {
        let y = ly0 + row as u32;
        let row_off = row * lw;
        for col in 0..lw {
            let x = lx0 + col as u32;
            let [pr, pg, pb, a] = layer_surf.read_pixel_premul(x, y);
            if a <= 0.0 {
                continue;
            }
            let mut factor = frame.opacity;
            if let Some(ref cov_buf) = mask_cov {
                let mc = cov_buf[row_off + col];
                if mc <= 0.0 {
                    continue;
                }
                factor *= mc;
            }
            if let Some(ref brush) = frame.opacity_brush {
                let wp = frame.inv_world_to_device.transform_point(D2d1Point2F {
                    x: x as f32 + 0.5,
                    y: y as f32 + 0.5,
                });
                let ba = brush.sample_world_premul(wp)[3].clamp(0.0, 1.0);
                if ba <= 0.0 {
                    continue;
                }
                factor *= ba;
            }
            if factor <= 0.0 {
                continue;
            }
            parent_surf.blend_pixel_premul(x, y, pr * factor, pg * factor, pb * factor, a * factor);
        }
    }
}

unsafe fn rt_flush_impl(this: *mut c_void, tag1: *mut u64, tag2: *mut u64) -> i32 {
    let Some((_, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.flush_to_wic_if_needed();
    if is_valid_mut_ptr(tag1) {
        unsafe { ptr::write_unaligned(tag1, g.tag1) };
    }
    if is_valid_mut_ptr(tag2) {
        unsafe { ptr::write_unaligned(tag2, g.tag2) };
    }
    S_OK
}

unsafe fn rt_save_drawing_state_impl(this: *mut c_void, block_ptr: *mut c_void) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(D2d1Payload::DrawingStateBlock { state: block, .. }) =
        (unsafe { valid_d2d1_obj(block_ptr) }).map(|o| &o.payload)
    else {
        return;
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut b = block
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    b.desc = D2d1DrawingStateDescription {
        antialias_mode: g.antialias_mode,
        text_antialias_mode: g.text_antialias_mode,
        tag1: g.tag1,
        tag2: g.tag2,
        transform: g.transform,
    };
}

unsafe fn rt_restore_drawing_state_impl(this: *mut c_void, block_ptr: *mut c_void) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let Some(D2d1Payload::DrawingStateBlock { state: block, .. }) =
        (unsafe { valid_d2d1_obj(block_ptr) }).map(|o| &o.payload)
    else {
        return;
    };
    let desc = block
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .desc;
    let mut g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.antialias_mode = desc.antialias_mode;
    g.text_antialias_mode = desc.text_antialias_mode;
    g.tag1 = desc.tag1;
    g.tag2 = desc.tag2;
    g.transform = desc.transform;
}

unsafe fn rt_push_clip_impl(this: *mut c_void, clip_rect: *const D2d1RectF, _aa: u32) {
    if !is_valid_ptr(clip_rect) {
        return;
    }
    if let Some((_, state)) = rt_parts(this) {
        let rc = unsafe { ptr::read_unaligned(clip_rect) };
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.clip_stack.len() >= D2D1_MAX_CLIP_DEPTH {
            g.clip_overflow_depth = g.clip_overflow_depth.saturating_add(1);
            return;
        }
        let bounds = g.transformed_clip_bounds(&rc);
        g.clip_stack.push(bounds);
    }
}

unsafe fn rt_pop_clip_impl(this: *mut c_void) {
    if let Some((_, state)) = rt_parts(this) {
        let mut g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.clip_overflow_depth > 0 {
            g.clip_overflow_depth -= 1;
            return;
        }
        let min_len = g.layer_stack.last().map_or(0, |l| l.saved_clip_len);
        if g.clip_stack.len() > min_len {
            g.clip_stack.pop();
        }
    }
}

unsafe fn rt_clear_impl(this: *mut c_void, color_ptr: *const D2d1ColorF) {
    let Some((_, state)) = rt_parts(this) else {
        return;
    };
    let color = if is_valid_ptr(color_ptr) {
        unsafe { ptr::read_unaligned(color_ptr) }
    } else {
        D2d1ColorF::default()
    };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let clip = g.active_clip();
    let Some(surf_arc) = g.active_surface() else {
        return;
    };
    let mut surf = surf_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    surf.clear_region(clip, color);
}

unsafe fn rt_begin_draw_impl(this: *mut c_void) {
    if let Some((_, state)) = rt_parts(this) {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_draw = true;
    }
}

unsafe fn rt_end_draw_impl(this: *mut c_void, tag1: *mut u64, tag2: *mut u64) -> i32 {
    let Some((_, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let mut g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.in_draw = false;
    g.flush_to_wic_if_needed();
    if is_valid_mut_ptr(tag1) {
        unsafe { ptr::write_unaligned(tag1, g.tag1) };
    }
    if is_valid_mut_ptr(tag2) {
        unsafe { ptr::write_unaligned(tag2, g.tag2) };
    }
    S_OK
}

unsafe fn rt_get_pixel_format_impl(
    this: *mut c_void,
    out: *mut D2d1PixelFormat,
) -> *mut D2d1PixelFormat {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let pf = match rt_parts(this) {
        Some((_, state)) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .format
        }
        None => D2d1PixelFormat::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, pf) };
    }
    out
}

unsafe fn rt_set_dpi_impl(this: *mut c_void, dpi_x: f32, dpi_y: f32) {
    if let Some((_, state)) = rt_parts(this) {
        let g = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut s = g
            .surface
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (x, y) = resolve_dpi(dpi_x, dpi_y, D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI);
        s.dpi_x = x;
        s.dpi_y = y;
    }
}

unsafe fn rt_get_dpi_impl(this: *mut c_void, dpi_x: *mut f32, dpi_y: *mut f32) {
    let (x, y) = match rt_parts(this) {
        Some((_, state)) => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let s = g
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (s.dpi_x, s.dpi_y)
        }
        None => (D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI),
    };
    if is_valid_mut_ptr(dpi_x) {
        unsafe { ptr::write_unaligned(dpi_x, x) };
    }
    if is_valid_mut_ptr(dpi_y) {
        unsafe { ptr::write_unaligned(dpi_y, y) };
    }
}

unsafe fn rt_get_size_impl(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let sz = match rt_parts(this) {
        Some((_, state)) => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let s = g
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            D2d1SizeF {
                width: (s.width as f32) * D2D1_DEFAULT_DPI / s.dpi_x,
                height: (s.height as f32) * D2D1_DEFAULT_DPI / s.dpi_y,
            }
        }
        None => D2d1SizeF::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, sz) };
    }
    out
}

unsafe fn rt_get_pixel_size_impl(this: *mut c_void, out: *mut D2d1SizeU) -> *mut D2d1SizeU {
    let (this, out) = unsafe { normalize_d2d1_sret_args(this, out) };
    let sz = match rt_parts(this) {
        Some((_, state)) => {
            let g = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let s = g
                .surface
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            D2d1SizeU {
                width: s.width,
                height: s.height,
            }
        }
        None => D2d1SizeU::default(),
    };
    if is_valid_mut_ptr(out) {
        unsafe { ptr::write_unaligned(out, sz) };
    }
    out
}

unsafe fn rt_get_max_bitmap_size_impl(_this: *mut c_void) -> u32 {
    D2D1_MAX_SURFACE_DIM
}

unsafe fn rt_is_supported_impl(
    _this: *mut c_void,
    props: *const D2d1RenderTargetProperties,
) -> i32 {
    if !is_valid_ptr(props) {
        return 0;
    }
    let p = unsafe { ptr::read_unaligned(props) };
    let fallback = D2d1PixelFormat {
        format: DXGI_FORMAT_B8G8R8A8_UNORM,
        alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
    };
    i32::from(resolve_pixel_format(p.pixel_format, fallback).is_some())
}

// Derived render target methods
unsafe fn brt_get_bitmap_impl(this: *mut c_void, pp_bitmap: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_bitmap) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_bitmap, ptr::null_mut()) };
    let Some((factory, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let surface = Arc::clone(
        &state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .surface,
    );
    let bmp = alloc_d2d1_com(D2d1Payload::Bitmap { factory, surface });
    unsafe { ptr::write_unaligned(pp_bitmap, bmp.cast()) };
    S_OK
}

unsafe fn hwnd_rt_check_window_state_impl(_this: *mut c_void) -> u32 {
    D2D1_WINDOW_STATE_NONE
}

unsafe fn hwnd_rt_resize_impl(this: *mut c_void, size_ptr: *const D2d1SizeU) -> i32 {
    if !is_valid_ptr(size_ptr) {
        return E_POINTER;
    }
    let Some((_, state)) = rt_parts(this) else {
        return E_INVALIDARG;
    };
    let sz = unsafe { ptr::read_unaligned(size_ptr) };
    let g = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut s = g
        .surface
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(new_surf) = PixelSurface::new(sz.width, sz.height, s.format, s.dpi_x, s.dpi_y) else {
        return E_INVALIDARG;
    };
    *s = new_surf;
    S_OK
}

unsafe fn hwnd_rt_get_hwnd_impl(this: *mut c_void) -> *mut c_void {
    match rt_parts(this) {
        Some((_, state)) => {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .hwnd
        }
        None => ptr::null_mut(),
    }
}

unsafe fn dc_rt_bind_dc_impl(
    _this: *mut c_void,
    _hdc: *mut c_void,
    _sub_rect: *const D2d1RectI,
) -> i32 {
    S_OK
}

d2d1_com_fn!(rt_create_bitmap(this: *mut c_void, sz: D2d1SizeU, data: *const c_void, pitch: u32, props: *const D2d1BitmapProperties, out: *mut *mut c_void) -> i32 => rt_create_bitmap_impl);
d2d1_com_fn!(rt_create_bitmap_from_wic(this: *mut c_void, src: *mut c_void, props: *const D2d1BitmapProperties, out: *mut *mut c_void) -> i32 => rt_create_bitmap_from_wic_impl);
d2d1_com_fn!(rt_create_shared_bitmap(this: *mut c_void, riid: *const Guid, data: *mut c_void, props: *const D2d1BitmapProperties, out: *mut *mut c_void) -> i32 => rt_create_shared_bitmap_impl);
d2d1_com_fn!(rt_create_bitmap_brush(this: *mut c_void, bmp: *mut c_void, bbp: *const D2d1BitmapBrushProperties, bp: *const D2d1BrushProperties, out: *mut *mut c_void) -> i32 => rt_create_bitmap_brush_impl);
d2d1_com_fn!(rt_create_solid_brush(this: *mut c_void, color: *const D2d1ColorF, bp: *const D2d1BrushProperties, out: *mut *mut c_void) -> i32 => rt_create_solid_brush_impl);
d2d1_com_fn!(rt_create_gradient_stops(this: *mut c_void, stops: *const D2d1GradientStop, count: u32, gamma: u32, ext: u32, out: *mut *mut c_void) -> i32 => rt_create_gradient_stops_impl);
d2d1_com_fn!(rt_create_linear_gradient_brush(this: *mut c_void, lgp: *const D2d1LinearGradientBrushProperties, bp: *const D2d1BrushProperties, gsc: *mut c_void, out: *mut *mut c_void) -> i32 => rt_create_linear_gradient_brush_impl);
d2d1_com_fn!(rt_create_radial_gradient_brush(this: *mut c_void, rgp: *const D2d1RadialGradientBrushProperties, bp: *const D2d1BrushProperties, gsc: *mut c_void, out: *mut *mut c_void) -> i32 => rt_create_radial_gradient_brush_impl);
d2d1_com_fn!(rt_create_compatible_rt(this: *mut c_void, ds: *const D2d1SizeF, dps: *const D2d1SizeU, df: *const D2d1PixelFormat, opts: u32, out: *mut *mut c_void) -> i32 => rt_create_compatible_rt_impl);
d2d1_com_fn!(rt_create_layer(this: *mut c_void, sz: *const D2d1SizeF, out: *mut *mut c_void) -> i32 => rt_create_layer_impl);
d2d1_com_fn!(rt_create_mesh(this: *mut c_void, out: *mut *mut c_void) -> i32 => rt_create_mesh_impl);
d2d1_com_fn!(rt_draw_line(this: *mut c_void, p0: D2d1Point2F, p1: D2d1Point2F, brush: *mut c_void, sw: f32, ss: *mut c_void) => rt_draw_line_impl);
d2d1_com_fn!(rt_draw_rect(this: *mut c_void, rc: *const D2d1RectF, brush: *mut c_void, sw: f32, ss: *mut c_void) => rt_draw_rect_impl);
d2d1_com_fn!(rt_fill_rect(this: *mut c_void, rc: *const D2d1RectF, brush: *mut c_void) => rt_fill_rect_impl);
d2d1_com_fn!(rt_draw_rrect(this: *mut c_void, rr: *const D2d1RoundedRect, brush: *mut c_void, sw: f32, ss: *mut c_void) => rt_draw_rrect_impl);
d2d1_com_fn!(rt_fill_rrect(this: *mut c_void, rr: *const D2d1RoundedRect, brush: *mut c_void) => rt_fill_rrect_impl);
d2d1_com_fn!(rt_draw_ellipse(this: *mut c_void, e: *const D2d1Ellipse, brush: *mut c_void, sw: f32, ss: *mut c_void) => rt_draw_ellipse_impl);
d2d1_com_fn!(rt_fill_ellipse(this: *mut c_void, e: *const D2d1Ellipse, brush: *mut c_void) => rt_fill_ellipse_impl);
d2d1_com_fn!(rt_draw_geometry(this: *mut c_void, geo: *mut c_void, brush: *mut c_void, sw: f32, ss: *mut c_void) => rt_draw_geometry_impl);
d2d1_com_fn!(rt_fill_geometry(this: *mut c_void, geo: *mut c_void, brush: *mut c_void, ob: *mut c_void) => rt_fill_geometry_impl);
d2d1_com_fn!(rt_fill_mesh(this: *mut c_void, mesh: *mut c_void, brush: *mut c_void) => rt_fill_mesh_impl);
d2d1_com_fn!(rt_fill_opacity_mask(this: *mut c_void, mask: *mut c_void, brush: *mut c_void, content: u32, dst: *const D2d1RectF, src: *const D2d1RectF) => rt_fill_opacity_mask_impl);
d2d1_com_fn!(rt_draw_bitmap(this: *mut c_void, bmp: *mut c_void, dst: *const D2d1RectF, op: f32, interp: u32, src: *const D2d1RectF) => rt_draw_bitmap_impl);
d2d1_com_fn!(rt_draw_text(this: *mut c_void, s: *const u16, slen: u32, tf: *mut c_void, lr: *const D2d1RectF, brush: *mut c_void, opts: u32, mm: u32) => rt_draw_text_impl);
d2d1_com_fn!(rt_draw_text_layout(this: *mut c_void, orig: D2d1Point2F, tl: *mut c_void, brush: *mut c_void, opts: u32) => rt_draw_text_layout_impl);
d2d1_com_fn!(rt_draw_glyph_run(this: *mut c_void, orig: D2d1Point2F, gr: *const c_void, brush: *mut c_void, mm: u32) => rt_draw_glyph_run_impl);
d2d1_com_fn!(rt_set_transform(this: *mut c_void, t: *const D2d1Matrix3x2F) => rt_set_transform_impl);
d2d1_com_fn!(rt_get_transform(this: *mut c_void, out: *mut D2d1Matrix3x2F) => rt_get_transform_impl);
d2d1_com_fn!(rt_set_aa(this: *mut c_void, m: u32) => rt_set_aa_impl);
d2d1_com_fn!(rt_get_aa(this: *mut c_void) -> u32 => rt_get_aa_impl);
d2d1_com_fn!(rt_set_text_aa(this: *mut c_void, m: u32) => rt_set_text_aa_impl);
d2d1_com_fn!(rt_get_text_aa(this: *mut c_void) -> u32 => rt_get_text_aa_impl);
d2d1_com_fn!(rt_set_trp(this: *mut c_void, trp: *mut c_void) => rt_set_trp_impl);
d2d1_com_fn!(rt_get_trp(this: *mut c_void, out: *mut *mut c_void) => rt_get_trp_impl);
d2d1_com_fn!(rt_set_tags(this: *mut c_void, t1: u64, t2: u64) => rt_set_tags_impl);
d2d1_com_fn!(rt_get_tags(this: *mut c_void, t1: *mut u64, t2: *mut u64) => rt_get_tags_impl);
d2d1_com_fn!(rt_push_layer(this: *mut c_void, p: *const c_void, l: *mut c_void) => rt_push_layer_impl);
d2d1_com_fn!(rt_pop_layer(this: *mut c_void) => rt_pop_layer_impl);
d2d1_com_fn!(rt_flush(this: *mut c_void, t1: *mut u64, t2: *mut u64) -> i32 => rt_flush_impl);
d2d1_com_fn!(rt_save_drawing_state(this: *mut c_void, b: *mut c_void) => rt_save_drawing_state_impl);
d2d1_com_fn!(rt_restore_drawing_state(this: *mut c_void, b: *mut c_void) => rt_restore_drawing_state_impl);
d2d1_com_fn!(rt_push_clip(this: *mut c_void, rc: *const D2d1RectF, aa: u32) => rt_push_clip_impl);
d2d1_com_fn!(rt_pop_clip(this: *mut c_void) => rt_pop_clip_impl);
d2d1_com_fn!(rt_clear(this: *mut c_void, c: *const D2d1ColorF) => rt_clear_impl);
d2d1_com_fn!(rt_begin_draw(this: *mut c_void) => rt_begin_draw_impl);
d2d1_com_fn!(rt_end_draw(this: *mut c_void, t1: *mut u64, t2: *mut u64) -> i32 => rt_end_draw_impl);
d2d1_com_fn!(rt_get_pixel_format(this: *mut c_void, out: *mut D2d1PixelFormat) -> *mut D2d1PixelFormat => rt_get_pixel_format_impl);
d2d1_com_fn!(rt_set_dpi(this: *mut c_void, x: f32, y: f32) => rt_set_dpi_impl);
d2d1_com_fn!(rt_get_dpi(this: *mut c_void, x: *mut f32, y: *mut f32) => rt_get_dpi_impl);
d2d1_com_fn!(rt_get_size(this: *mut c_void, out: *mut D2d1SizeF) -> *mut D2d1SizeF => rt_get_size_impl);
d2d1_com_fn!(rt_get_pixel_size(this: *mut c_void, out: *mut D2d1SizeU) -> *mut D2d1SizeU => rt_get_pixel_size_impl);
d2d1_com_fn!(rt_get_max_bitmap_size(this: *mut c_void) -> u32 => rt_get_max_bitmap_size_impl);
d2d1_com_fn!(rt_is_supported(this: *mut c_void, p: *const D2d1RenderTargetProperties) -> i32 => rt_is_supported_impl);
d2d1_com_fn!(brt_get_bitmap(this: *mut c_void, out: *mut *mut c_void) -> i32 => brt_get_bitmap_impl);
d2d1_com_fn!(hwnd_rt_check_window_state(this: *mut c_void) -> u32 => hwnd_rt_check_window_state_impl);
d2d1_com_fn!(hwnd_rt_resize(this: *mut c_void, sz: *const D2d1SizeU) -> i32 => hwnd_rt_resize_impl);
d2d1_com_fn!(hwnd_rt_get_hwnd(this: *mut c_void) -> *mut c_void => hwnd_rt_get_hwnd_impl);
d2d1_com_fn!(dc_rt_bind_dc(this: *mut c_void, hdc: *mut c_void, sr: *const D2d1RectI) -> i32 => dc_rt_bind_dc_impl);

// ---- ID2D1Factory ----

fn get_factory(ptr: *mut c_void) -> Option<Arc<D2d1FactoryState>> {
    match (unsafe { valid_d2d1_obj(ptr) }).map(|o| &o.payload) {
        Some(D2d1Payload::Factory(f)) => Some(Arc::clone(f)),
        _ => None,
    }
}

unsafe fn fac_reload_metrics_impl(_this: *mut c_void) -> i32 {
    S_OK
}

unsafe fn fac_get_desktop_dpi_impl(_this: *mut c_void, dpi_x: *mut f32, dpi_y: *mut f32) {
    if is_valid_mut_ptr(dpi_x) {
        unsafe { ptr::write_unaligned(dpi_x, D2D1_DEFAULT_DPI) };
    }
    if is_valid_mut_ptr(dpi_y) {
        unsafe { ptr::write_unaligned(dpi_y, D2D1_DEFAULT_DPI) };
    }
}

unsafe fn fac_create_rect_geo_impl(
    this: *mut c_void,
    rect: *const D2d1RectF,
    pp_geo: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    if !is_valid_ptr(rect) {
        return E_POINTER;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: 0,
        kind: GeometryKind::Rectangle(unsafe { ptr::read_unaligned(rect) }),
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_rrect_geo_impl(
    this: *mut c_void,
    rr: *const D2d1RoundedRect,
    pp_geo: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    if !is_valid_ptr(rr) {
        return E_POINTER;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: 0,
        kind: GeometryKind::RoundedRectangle(unsafe { ptr::read_unaligned(rr) }),
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_ellipse_geo_impl(
    this: *mut c_void,
    ellipse: *const D2d1Ellipse,
    pp_geo: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    if !is_valid_ptr(ellipse) {
        return E_POINTER;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: 0,
        kind: GeometryKind::Ellipse(unsafe { ptr::read_unaligned(ellipse) }),
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_geo_group_impl(
    this: *mut c_void,
    fill_mode: u32,
    geos: *const *mut c_void,
    count: u32,
    pp_geo: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    if count > 0 && !is_valid_ptr(geos) {
        return E_POINTER;
    }
    if (count as usize) > D2D1_MAX_GEOMETRY_FIGURES {
        return E_INVALIDARG;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let mut sources = Vec::with_capacity(count as usize);
    let mut max_child_depth = 0usize;
    for i in 0..count as usize {
        let gp = unsafe { ptr::read_unaligned(geos.add(i)) };
        let Some(g) = geometry_data(gp) else {
            return E_INVALIDARG;
        };
        max_child_depth = max_child_depth.max(g.depth);
        sources.push(g);
    }
    let next_depth = if sources.is_empty() {
        0
    } else {
        max_child_depth.saturating_add(1)
    };
    if next_depth > D2D1_MAX_GEOMETRY_DEPTH {
        return E_INVALIDARG;
    }
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: next_depth,
        kind: GeometryKind::Group { fill_mode, sources },
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_xform_geo_impl(
    this: *mut c_void,
    source_ptr: *mut c_void,
    transform_ptr: *const D2d1Matrix3x2F,
    pp_geo: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    if !is_valid_ptr(transform_ptr) {
        return E_POINTER;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let Some(source) = geometry_data(source_ptr) else {
        return E_INVALIDARG;
    };
    let next_depth = source.depth.saturating_add(1);
    if next_depth > D2D1_MAX_GEOMETRY_DEPTH {
        return E_INVALIDARG;
    }
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: next_depth,
        kind: GeometryKind::Transformed {
            source,
            transform: unsafe { ptr::read_unaligned(transform_ptr) },
        },
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_path_geo_impl(this: *mut c_void, pp_geo: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_geo) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_geo, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let obj = alloc_d2d1_com(D2d1Payload::Geometry(Arc::new(GeometryData {
        factory,
        depth: 0,
        kind: GeometryKind::Path(Arc::new(Mutex::new(PathGeometryState::default()))),
    })));
    unsafe { ptr::write_unaligned(pp_geo, obj.cast()) };
    S_OK
}

unsafe fn fac_create_stroke_style_impl(
    this: *mut c_void,
    props_ptr: *const D2d1StrokeStyleProperties,
    dashes_ptr: *const f32,
    dashes_count: u32,
    pp_style: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_style) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_style, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let props = if is_valid_ptr(props_ptr) {
        unsafe { ptr::read_unaligned(props_ptr) }
    } else {
        D2d1StrokeStyleProperties::default()
    };
    let mut dashes = Vec::new();
    if dashes_count > 0 && is_valid_ptr(dashes_ptr) {
        for i in 0..(dashes_count as usize).min(1024) {
            dashes.push(unsafe { ptr::read_unaligned(dashes_ptr.add(i)) });
        }
    }
    let obj = alloc_d2d1_com(D2d1Payload::StrokeStyle {
        factory,
        state: Arc::new(StrokeStyleState { props, dashes }),
    });
    unsafe { ptr::write_unaligned(pp_style, obj.cast()) };
    S_OK
}

unsafe fn fac_create_dsb_impl(
    this: *mut c_void,
    desc_ptr: *const D2d1DrawingStateDescription,
    trp: *mut c_void,
    pp_block: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_block) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_block, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let desc = if is_valid_ptr(desc_ptr) {
        unsafe { ptr::read_unaligned(desc_ptr) }
    } else {
        D2d1DrawingStateDescription::default()
    };
    let text_rendering_params = if is_valid_mut_ptr(trp) {
        unsafe { com_add_ref_raw(trp) };
        Some(trp)
    } else {
        None
    };
    let obj = alloc_d2d1_com(D2d1Payload::DrawingStateBlock {
        factory,
        state: Arc::new(Mutex::new(DrawingStateBlockState {
            desc,
            text_rendering_params,
        })),
    });
    unsafe { ptr::write_unaligned(pp_block, obj.cast()) };
    S_OK
}

fn default_rt_format() -> D2d1PixelFormat {
    D2d1PixelFormat {
        format: DXGI_FORMAT_B8G8R8A8_UNORM,
        alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
    }
}

unsafe fn fac_create_wic_rt_impl(
    this: *mut c_void,
    wic_bmp: *mut c_void,
    rt_props_ptr: *const D2d1RenderTargetProperties,
    pp_rt: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_rt) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_rt, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let override_props = if is_valid_ptr(rt_props_ptr) {
        let p = unsafe { ptr::read_unaligned(rt_props_ptr) };
        Some(D2d1BitmapProperties {
            pixel_format: p.pixel_format,
            dpi_x: p.dpi_x,
            dpi_y: p.dpi_y,
        })
    } else {
        None
    };
    let surf = match unsafe { read_surface_from_wic_source(wic_bmp, override_props) } {
        Ok(s) => s,
        Err(hr) => return hr,
    };
    unsafe { com_add_ref_raw(wic_bmp) };
    let rt = alloc_d2d1_com(D2d1Payload::RenderTarget {
        factory,
        state: Arc::new(Mutex::new(RenderTargetState {
            kind: RenderTargetKind::Wic,
            hwnd: ptr::null_mut(),
            wic_bitmap: wic_bmp,
            dxgi_target: None,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        })),
    });
    unsafe { ptr::write_unaligned(pp_rt, rt.cast()) };
    S_OK
}

unsafe fn fac_create_hwnd_rt_impl(
    this: *mut c_void,
    rt_props_ptr: *const D2d1RenderTargetProperties,
    hwnd_props_ptr: *const D2d1HwndRenderTargetProperties,
    pp_rt: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_rt) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_rt, ptr::null_mut()) };
    if !is_valid_ptr(hwnd_props_ptr) {
        return E_POINTER;
    }
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let hp = unsafe { ptr::read_unaligned(hwnd_props_ptr) };
    let rp = if is_valid_ptr(rt_props_ptr) {
        unsafe { ptr::read_unaligned(rt_props_ptr) }
    } else {
        D2d1RenderTargetProperties::default()
    };
    let Some(fmt) = resolve_pixel_format(rp.pixel_format, default_rt_format()) else {
        return D2DERR_UNSUPPORTED_PIXEL_FORMAT;
    };
    let (dpi_x, dpi_y) = resolve_dpi(rp.dpi_x, rp.dpi_y, D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI);
    let w = hp.pixel_size.width.max(1);
    let h = hp.pixel_size.height.max(1);
    let Some(surf) = PixelSurface::new(w, h, fmt, dpi_x, dpi_y) else {
        return E_INVALIDARG;
    };
    let rt = alloc_d2d1_com(D2d1Payload::RenderTarget {
        factory,
        state: Arc::new(Mutex::new(RenderTargetState {
            kind: RenderTargetKind::Hwnd,
            hwnd: hp.hwnd,
            wic_bitmap: ptr::null_mut(),
            dxgi_target: None,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        })),
    });
    unsafe { ptr::write_unaligned(pp_rt, rt.cast()) };
    S_OK
}

unsafe fn fac_create_dxgi_rt_impl(
    this: *mut c_void,
    dxgi_surface: *mut c_void,
    rt_props_ptr: *const D2d1RenderTargetProperties,
    pp_rt: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_rt) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_rt, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let rp = if is_valid_ptr(rt_props_ptr) {
        unsafe { ptr::read_unaligned(rt_props_ptr) }
    } else {
        D2d1RenderTargetProperties::default()
    };
    let dxgi_target = unsafe { crate::d3d11_com::dxgi_surface_target(dxgi_surface) };
    let fallback_fmt = match dxgi_target.as_ref().map(|t| t.dxgi_format) {
        Some(28 | 29) => D2d1PixelFormat {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        _ => default_rt_format(),
    };
    let Some(fmt) = resolve_pixel_format(rp.pixel_format, fallback_fmt) else {
        return D2DERR_UNSUPPORTED_PIXEL_FORMAT;
    };
    let (w, h) = match dxgi_target.as_ref() {
        Some(t) => (t.width.max(1), t.height.max(1)),
        None => (256, 256),
    };
    let (dpi_x, dpi_y) = resolve_dpi(rp.dpi_x, rp.dpi_y, D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI);
    let Some(surf) = PixelSurface::new(w, h, fmt, dpi_x, dpi_y) else {
        return E_OUTOFMEMORY;
    };
    let rt = alloc_d2d1_com(D2d1Payload::RenderTarget {
        factory,
        state: Arc::new(Mutex::new(RenderTargetState {
            kind: RenderTargetKind::Wic,
            hwnd: ptr::null_mut(),
            wic_bitmap: ptr::null_mut(),
            dxgi_target,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        })),
    });
    unsafe { ptr::write_unaligned(pp_rt, rt.cast()) };
    S_OK
}

unsafe fn fac_create_dc_rt_impl(
    this: *mut c_void,
    rt_props_ptr: *const D2d1RenderTargetProperties,
    pp_rt: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_rt) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_rt, ptr::null_mut()) };
    let Some(factory) = get_factory(this) else {
        return E_INVALIDARG;
    };
    let rp = if is_valid_ptr(rt_props_ptr) {
        unsafe { ptr::read_unaligned(rt_props_ptr) }
    } else {
        D2d1RenderTargetProperties::default()
    };
    let Some(fmt) = resolve_pixel_format(rp.pixel_format, default_rt_format()) else {
        return D2DERR_UNSUPPORTED_PIXEL_FORMAT;
    };
    let (dpi_x, dpi_y) = resolve_dpi(rp.dpi_x, rp.dpi_y, D2D1_DEFAULT_DPI, D2D1_DEFAULT_DPI);
    let Some(surf) = PixelSurface::new(256, 256, fmt, dpi_x, dpi_y) else {
        return E_OUTOFMEMORY;
    };
    let rt = alloc_d2d1_com(D2d1Payload::RenderTarget {
        factory,
        state: Arc::new(Mutex::new(RenderTargetState {
            kind: RenderTargetKind::Dc,
            hwnd: ptr::null_mut(),
            wic_bitmap: ptr::null_mut(),
            dxgi_target: None,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        })),
    });
    unsafe { ptr::write_unaligned(pp_rt, rt.cast()) };
    S_OK
}

d2d1_com_fn!(fac_reload_metrics(this: *mut c_void) -> i32 => fac_reload_metrics_impl);
d2d1_com_fn!(fac_get_desktop_dpi(this: *mut c_void, dx: *mut f32, dy: *mut f32) => fac_get_desktop_dpi_impl);
d2d1_com_fn!(fac_create_rect_geo(this: *mut c_void, rc: *const D2d1RectF, out: *mut *mut c_void) -> i32 => fac_create_rect_geo_impl);
d2d1_com_fn!(fac_create_rrect_geo(this: *mut c_void, rr: *const D2d1RoundedRect, out: *mut *mut c_void) -> i32 => fac_create_rrect_geo_impl);
d2d1_com_fn!(fac_create_ellipse_geo(this: *mut c_void, e: *const D2d1Ellipse, out: *mut *mut c_void) -> i32 => fac_create_ellipse_geo_impl);
d2d1_com_fn!(fac_create_geo_group(this: *mut c_void, fm: u32, gs: *const *mut c_void, c: u32, out: *mut *mut c_void) -> i32 => fac_create_geo_group_impl);
d2d1_com_fn!(fac_create_xform_geo(this: *mut c_void, s: *mut c_void, t: *const D2d1Matrix3x2F, out: *mut *mut c_void) -> i32 => fac_create_xform_geo_impl);
d2d1_com_fn!(fac_create_path_geo(this: *mut c_void, out: *mut *mut c_void) -> i32 => fac_create_path_geo_impl);
d2d1_com_fn!(fac_create_stroke_style(this: *mut c_void, p: *const D2d1StrokeStyleProperties, d: *const f32, c: u32, out: *mut *mut c_void) -> i32 => fac_create_stroke_style_impl);
d2d1_com_fn!(fac_create_dsb(this: *mut c_void, d: *const D2d1DrawingStateDescription, trp: *mut c_void, out: *mut *mut c_void) -> i32 => fac_create_dsb_impl);
d2d1_com_fn!(fac_create_wic_rt(this: *mut c_void, t: *mut c_void, rp: *const D2d1RenderTargetProperties, out: *mut *mut c_void) -> i32 => fac_create_wic_rt_impl);
d2d1_com_fn!(fac_create_hwnd_rt(this: *mut c_void, rp: *const D2d1RenderTargetProperties, hp: *const D2d1HwndRenderTargetProperties, out: *mut *mut c_void) -> i32 => fac_create_hwnd_rt_impl);
d2d1_com_fn!(fac_create_dxgi_rt(this: *mut c_void, s: *mut c_void, rp: *const D2d1RenderTargetProperties, out: *mut *mut c_void) -> i32 => fac_create_dxgi_rt_impl);
d2d1_com_fn!(fac_create_dc_rt(this: *mut c_void, rp: *const D2d1RenderTargetProperties, out: *mut *mut c_void) -> i32 => fac_create_dc_rt_impl);

// ---- Static VTables (Exact Windows x64 Slot Order) ----

fn make_ptr(f: usize) -> *const c_void {
    f as *const c_void
}

struct SyncVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Send for SyncVTable<N> {}
unsafe impl<const N: usize> Sync for SyncVTable<N> {}

impl<const N: usize> SyncVTable<N> {
    fn as_ptr(&self) -> *const *const c_void {
        self.0.as_ptr()
    }
}

macro_rules! vtable_fn {
    ($name:ident, $len:expr, [ $($slot:expr),* $(,)? ]) => {
        fn $name() -> *const *const c_void {
            static VTBL: OnceLock<SyncVTable<$len>> = OnceLock::new();
            VTBL.get_or_init(|| SyncVTable([ $( make_ptr($slot as *const () as usize) ),* ]))
                .as_ptr()
        }
    };
}

// ID2D1Factory (17 slots) + ID2D1Factory1 (slots 17..=26 -> 27 slots total)
vtable_fn!(
    factory_vtable,
    27,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        fac_reload_metrics,
        fac_get_desktop_dpi,
        fac_create_rect_geo,
        fac_create_rrect_geo,
        fac_create_ellipse_geo,
        fac_create_geo_group,
        fac_create_xform_geo,
        fac_create_path_geo,
        fac_create_stroke_style,
        fac_create_dsb,
        fac_create_wic_rt,
        fac_create_hwnd_rt,
        fac_create_dxgi_rt,
        fac_create_dc_rt,
        // ID2D1Factory1 slots 17..=26 (explicitly unimplemented)
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
        stub_notimpl,
    ]
);

// ID2D1SolidColorBrush (10 slots)
vtable_fn!(
    solid_brush_vtable,
    10,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        brush_set_opacity,
        brush_set_transform,
        brush_get_opacity,
        brush_get_transform,
        solid_brush_set_color,
        solid_brush_get_color,
    ]
);

// ID2D1BitmapBrush (16 slots)
vtable_fn!(
    bitmap_brush_vtable,
    16,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        brush_set_opacity,
        brush_set_transform,
        brush_get_opacity,
        brush_get_transform,
        bb_set_extend_mode_x,
        bb_set_extend_mode_y,
        bb_set_interpolation_mode,
        bb_set_bitmap,
        bb_get_extend_mode_x,
        bb_get_extend_mode_y,
        bb_get_interpolation_mode,
        bb_get_bitmap,
    ]
);

// ID2D1GradientStopCollection (8 slots)
vtable_fn!(
    gradient_stop_collection_vtable,
    8,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        gsc_get_count,
        gsc_get_stops,
        gsc_get_gamma,
        gsc_get_extend_mode,
    ]
);

// ID2D1LinearGradientBrush (13 slots)
vtable_fn!(
    linear_gradient_brush_vtable,
    13,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        brush_set_opacity,
        brush_set_transform,
        brush_get_opacity,
        brush_get_transform,
        lgb_set_start,
        lgb_set_end,
        lgb_get_start,
        lgb_get_end,
        lgb_get_stops,
    ]
);

// ID2D1RadialGradientBrush (17 slots)
vtable_fn!(
    radial_gradient_brush_vtable,
    17,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        brush_set_opacity,
        brush_set_transform,
        brush_get_opacity,
        brush_get_transform,
        rgb_set_center,
        rgb_set_origin_offset,
        rgb_set_radius_x,
        rgb_set_radius_y,
        rgb_get_center,
        rgb_get_origin_offset,
        rgb_get_radius_x,
        rgb_get_radius_y,
        rgb_get_stops,
    ]
);

// ID2D1StrokeStyle (13 slots)
vtable_fn!(
    stroke_style_vtable,
    13,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        ss_get_start_cap,
        ss_get_end_cap,
        ss_get_dash_cap,
        ss_get_miter_limit,
        ss_get_line_join,
        ss_get_dash_offset,
        ss_get_dash_style,
        ss_get_dashes_count,
        ss_get_dashes,
    ]
);

// ID2D1DrawingStateBlock (8 slots)
vtable_fn!(
    drawing_state_block_vtable,
    8,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        dsb_get_desc,
        dsb_set_desc,
        dsb_set_trp,
        dsb_get_trp,
    ]
);

// ID2D1Layer (5 slots)
vtable_fn!(
    layer_vtable,
    5,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        layer_get_size,
    ]
);

// ID2D1Bitmap (11 slots)
vtable_fn!(
    bitmap_vtable,
    11,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        bmp_get_size,
        bmp_get_pixel_size,
        bmp_get_pixel_format,
        bmp_get_dpi,
        bmp_copy_from_bitmap,
        bmp_copy_from_rt,
        bmp_copy_from_memory,
    ]
);

// ID2D1RectangleGeometry (18 slots)
vtable_fn!(
    rect_geometry_vtable,
    18,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        rect_geo_get_rect,
    ]
);

// ID2D1RoundedRectangleGeometry (18 slots)
vtable_fn!(
    rounded_rect_geometry_vtable,
    18,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        rrect_geo_get_rect,
    ]
);

// ID2D1EllipseGeometry (18 slots)
vtable_fn!(
    ellipse_geometry_vtable,
    18,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        ellipse_geo_get_ellipse,
    ]
);

// ID2D1GeometryGroup (20 slots)
vtable_fn!(
    geometry_group_vtable,
    20,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        grp_get_fill_mode,
        grp_get_count,
        grp_get_sources,
    ]
);

// ID2D1TransformedGeometry (19 slots)
vtable_fn!(
    transformed_geometry_vtable,
    19,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        xform_get_source,
        xform_get_transform,
    ]
);

// ID2D1PathGeometry (21 slots)
vtable_fn!(
    path_geometry_vtable,
    21,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        geo_get_bounds,
        geo_get_widened_bounds,
        geo_stroke_contains_point,
        geo_fill_contains_point,
        geo_compare,
        geo_simplify,
        geo_tessellate,
        geo_combine,
        geo_outline,
        geo_compute_area,
        geo_compute_length,
        geo_compute_point_at_length,
        geo_widen,
        path_open,
        path_stream,
        path_get_segment_count,
        path_get_figure_count,
    ]
);

// ID2D1GeometrySink (15 slots)
vtable_fn!(
    geometry_sink_vtable,
    15,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        sink_set_fill_mode,
        sink_set_segment_flags,
        sink_begin_figure,
        sink_add_lines,
        sink_add_beziers,
        sink_end_figure,
        sink_close,
        sink_add_line,
        sink_add_bezier,
        sink_add_qbezier,
        sink_add_qbeziers,
        sink_add_arc,
    ]
);

// ID2D1RenderTarget (57 slots: indices 0..=56)
vtable_fn!(
    render_target_vtable,
    57,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        rt_create_bitmap,
        rt_create_bitmap_from_wic,
        rt_create_shared_bitmap,
        rt_create_bitmap_brush,
        rt_create_solid_brush,
        rt_create_gradient_stops,
        rt_create_linear_gradient_brush,
        rt_create_radial_gradient_brush,
        rt_create_compatible_rt,
        rt_create_layer,
        rt_create_mesh,
        rt_draw_line,
        rt_draw_rect,
        rt_fill_rect,
        rt_draw_rrect,
        rt_fill_rrect,
        rt_draw_ellipse,
        rt_fill_ellipse,
        rt_draw_geometry,
        rt_fill_geometry,
        rt_fill_mesh,
        rt_fill_opacity_mask,
        rt_draw_bitmap,
        rt_draw_text,
        rt_draw_text_layout,
        rt_draw_glyph_run,
        rt_set_transform,
        rt_get_transform,
        rt_set_aa,
        rt_get_aa,
        rt_set_text_aa,
        rt_get_text_aa,
        rt_set_trp,
        rt_get_trp,
        rt_set_tags,
        rt_get_tags,
        rt_push_layer,
        rt_pop_layer,
        rt_flush,
        rt_save_drawing_state,
        rt_restore_drawing_state,
        rt_push_clip,
        rt_pop_clip,
        rt_clear,
        rt_begin_draw,
        rt_end_draw,
        rt_get_pixel_format,
        rt_set_dpi,
        rt_get_dpi,
        rt_get_size,
        rt_get_pixel_size,
        rt_get_max_bitmap_size,
        rt_is_supported,
    ]
);

// ID2D1BitmapRenderTarget (58 slots)
vtable_fn!(
    bitmap_render_target_vtable,
    58,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        rt_create_bitmap,
        rt_create_bitmap_from_wic,
        rt_create_shared_bitmap,
        rt_create_bitmap_brush,
        rt_create_solid_brush,
        rt_create_gradient_stops,
        rt_create_linear_gradient_brush,
        rt_create_radial_gradient_brush,
        rt_create_compatible_rt,
        rt_create_layer,
        rt_create_mesh,
        rt_draw_line,
        rt_draw_rect,
        rt_fill_rect,
        rt_draw_rrect,
        rt_fill_rrect,
        rt_draw_ellipse,
        rt_fill_ellipse,
        rt_draw_geometry,
        rt_fill_geometry,
        rt_fill_mesh,
        rt_fill_opacity_mask,
        rt_draw_bitmap,
        rt_draw_text,
        rt_draw_text_layout,
        rt_draw_glyph_run,
        rt_set_transform,
        rt_get_transform,
        rt_set_aa,
        rt_get_aa,
        rt_set_text_aa,
        rt_get_text_aa,
        rt_set_trp,
        rt_get_trp,
        rt_set_tags,
        rt_get_tags,
        rt_push_layer,
        rt_pop_layer,
        rt_flush,
        rt_save_drawing_state,
        rt_restore_drawing_state,
        rt_push_clip,
        rt_pop_clip,
        rt_clear,
        rt_begin_draw,
        rt_end_draw,
        rt_get_pixel_format,
        rt_set_dpi,
        rt_get_dpi,
        rt_get_size,
        rt_get_pixel_size,
        rt_get_max_bitmap_size,
        rt_is_supported,
        brt_get_bitmap,
    ]
);

// ID2D1HwndRenderTarget (60 slots)
vtable_fn!(
    hwnd_render_target_vtable,
    60,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        rt_create_bitmap,
        rt_create_bitmap_from_wic,
        rt_create_shared_bitmap,
        rt_create_bitmap_brush,
        rt_create_solid_brush,
        rt_create_gradient_stops,
        rt_create_linear_gradient_brush,
        rt_create_radial_gradient_brush,
        rt_create_compatible_rt,
        rt_create_layer,
        rt_create_mesh,
        rt_draw_line,
        rt_draw_rect,
        rt_fill_rect,
        rt_draw_rrect,
        rt_fill_rrect,
        rt_draw_ellipse,
        rt_fill_ellipse,
        rt_draw_geometry,
        rt_fill_geometry,
        rt_fill_mesh,
        rt_fill_opacity_mask,
        rt_draw_bitmap,
        rt_draw_text,
        rt_draw_text_layout,
        rt_draw_glyph_run,
        rt_set_transform,
        rt_get_transform,
        rt_set_aa,
        rt_get_aa,
        rt_set_text_aa,
        rt_get_text_aa,
        rt_set_trp,
        rt_get_trp,
        rt_set_tags,
        rt_get_tags,
        rt_push_layer,
        rt_pop_layer,
        rt_flush,
        rt_save_drawing_state,
        rt_restore_drawing_state,
        rt_push_clip,
        rt_pop_clip,
        rt_clear,
        rt_begin_draw,
        rt_end_draw,
        rt_get_pixel_format,
        rt_set_dpi,
        rt_get_dpi,
        rt_get_size,
        rt_get_pixel_size,
        rt_get_max_bitmap_size,
        rt_is_supported,
        hwnd_rt_check_window_state,
        hwnd_rt_resize,
        hwnd_rt_get_hwnd,
    ]
);

// ID2D1DCRenderTarget (58 slots)
vtable_fn!(
    dc_render_target_vtable,
    58,
    [
        unk_qi,
        unk_add_ref,
        unk_release,
        res_get_factory,
        rt_create_bitmap,
        rt_create_bitmap_from_wic,
        rt_create_shared_bitmap,
        rt_create_bitmap_brush,
        rt_create_solid_brush,
        rt_create_gradient_stops,
        rt_create_linear_gradient_brush,
        rt_create_radial_gradient_brush,
        rt_create_compatible_rt,
        rt_create_layer,
        rt_create_mesh,
        rt_draw_line,
        rt_draw_rect,
        rt_fill_rect,
        rt_draw_rrect,
        rt_fill_rrect,
        rt_draw_ellipse,
        rt_fill_ellipse,
        rt_draw_geometry,
        rt_fill_geometry,
        rt_fill_mesh,
        rt_fill_opacity_mask,
        rt_draw_bitmap,
        rt_draw_text,
        rt_draw_text_layout,
        rt_draw_glyph_run,
        rt_set_transform,
        rt_get_transform,
        rt_set_aa,
        rt_get_aa,
        rt_set_text_aa,
        rt_get_text_aa,
        rt_set_trp,
        rt_get_trp,
        rt_set_tags,
        rt_get_tags,
        rt_push_layer,
        rt_pop_layer,
        rt_flush,
        rt_save_drawing_state,
        rt_restore_drawing_state,
        rt_push_clip,
        rt_pop_clip,
        rt_clear,
        rt_begin_draw,
        rt_end_draw,
        rt_get_pixel_format,
        rt_set_dpi,
        rt_get_dpi,
        rt_get_size,
        rt_get_pixel_size,
        rt_get_max_bitmap_size,
        rt_is_supported,
        dc_rt_bind_dc,
    ]
);

// ---- `d2d1.dll` Export Entrypoints ----

unsafe fn d2d1_create_factory_core(
    factory_type: u32,
    riid: *const Guid,
    _factory_options: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_factory) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_factory, ptr::null_mut()) };
    if factory_type > D2D1_FACTORY_TYPE_MULTI_THREADED {
        return E_INVALIDARG;
    }
    let Some(req_iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_POINTER;
    };
    if req_iid == crate::d3d11on12_d2d::IID_ID2D1_FACTORY2
        || req_iid == crate::d3d11on12_d2d::IID_ID2D1_FACTORY3
    {
        // Route ID2D1Factory2/3 creation through the D3D11On12-aware factory so
        // CreateDevice accepts IDXGIDevice instances from D3D11On12CreateDevice.
        return unsafe {
            crate::d3d11on12_d2d::hle_d2d1_create_factory(
                factory_type,
                riid,
                _factory_options,
                pp_factory.cast(),
            )
        };
    }
    if req_iid != IID_IUNKNOWN && req_iid != IID_ID2D1_FACTORY && req_iid != IID_ID2D1_FACTORY1 {
        return E_NOINTERFACE;
    }
    let obj = alloc_d2d1_com(D2d1Payload::Factory(Arc::new(D2d1FactoryState {
        factory_type,
    })));
    let _ = obj_factory_type(obj);
    unsafe { ptr::write_unaligned(pp_factory, obj.cast()) };
    S_OK
}

fn obj_factory_type(obj: *mut D2d1ComObject) -> u32 {
    match unsafe { &(*obj).payload } {
        D2d1Payload::Factory(f) => f.factory_type,
        _ => 0,
    }
}

unsafe fn d2d1_make_rotate_matrix_core(
    angle: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    if !is_valid_mut_ptr(matrix) {
        return;
    }
    unsafe { ptr::write_unaligned(matrix, D2d1Matrix3x2F::rotation(angle, center)) };
}

unsafe fn d2d1_make_skew_matrix_core(
    angle_x: f32,
    angle_y: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    if !is_valid_mut_ptr(matrix) {
        return;
    }
    unsafe { ptr::write_unaligned(matrix, D2d1Matrix3x2F::skew(angle_x, angle_y, center)) };
}

unsafe fn d2d1_is_matrix_invertible_core(matrix: *const D2d1Matrix3x2F) -> i32 {
    if !is_valid_ptr(matrix) {
        return 0;
    }
    let m = unsafe { ptr::read_unaligned(matrix) };
    i32::from(m.is_invertible())
}

unsafe fn d2d1_invert_matrix_core(matrix: *mut D2d1Matrix3x2F) -> i32 {
    if !is_valid_mut_ptr(matrix) {
        return 0;
    }
    let m = unsafe { ptr::read_unaligned(matrix) };
    let Some(inv) = m.invert() else {
        return 0;
    };
    unsafe { ptr::write_unaligned(matrix, inv) };
    1
}

/// HLE implementation of `d2d1.dll!D2D1CreateFactory`.
///
/// # Safety
/// `riid`, `p_factory_options`, and `pp_factory` must point to valid guest memory when non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_create_factory(
    factory_type: u32,
    riid: *const Guid,
    p_factory_options: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    unsafe { d2d1_create_factory_core(factory_type, riid, p_factory_options, pp_factory) }
}

/// HLE implementation of `d2d1.dll!D2D1CreateFactory`.
///
/// # Safety
/// `riid`, `p_factory_options`, and `pp_factory` must point to valid guest memory when non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_create_factory(
    factory_type: u32,
    riid: *const Guid,
    p_factory_options: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    unsafe { d2d1_create_factory_core(factory_type, riid, p_factory_options, pp_factory) }
}

/// HLE implementation of `d2d1.dll!D2D1MakeRotateMatrix`.
///
/// # Safety
/// `matrix` must be non-null and writable.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_make_rotate_matrix(
    angle: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    unsafe { d2d1_make_rotate_matrix_core(angle, center, matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1MakeRotateMatrix`.
///
/// # Safety
/// `matrix` must be non-null and writable.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_make_rotate_matrix(
    angle: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    unsafe { d2d1_make_rotate_matrix_core(angle, center, matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1MakeSkewMatrix`.
///
/// # Safety
/// `matrix` must be non-null and writable.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_make_skew_matrix(
    angle_x: f32,
    angle_y: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    unsafe { d2d1_make_skew_matrix_core(angle_x, angle_y, center, matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1MakeSkewMatrix`.
///
/// # Safety
/// `matrix` must be non-null and writable.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_make_skew_matrix(
    angle_x: f32,
    angle_y: f32,
    center: D2d1Point2F,
    matrix: *mut D2d1Matrix3x2F,
) {
    unsafe { d2d1_make_skew_matrix_core(angle_x, angle_y, center, matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1IsMatrixInvertible`.
///
/// # Safety
/// `matrix` must point to a valid `D2d1Matrix3x2F` when non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_is_matrix_invertible(matrix: *const D2d1Matrix3x2F) -> i32 {
    unsafe { d2d1_is_matrix_invertible_core(matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1IsMatrixInvertible`.
///
/// # Safety
/// `matrix` must point to a valid `D2d1Matrix3x2F` when non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_is_matrix_invertible(matrix: *const D2d1Matrix3x2F) -> i32 {
    unsafe { d2d1_is_matrix_invertible_core(matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1InvertMatrix`.
///
/// # Safety
/// `matrix` must point to a valid writable `D2d1Matrix3x2F` when non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_invert_matrix(matrix: *mut D2d1Matrix3x2F) -> i32 {
    unsafe { d2d1_invert_matrix_core(matrix) }
}

/// HLE implementation of `d2d1.dll!D2D1InvertMatrix`.
///
/// # Safety
/// `matrix` must point to a valid writable `D2d1Matrix3x2F` when non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_invert_matrix(matrix: *mut D2d1Matrix3x2F) -> i32 {
    unsafe { d2d1_invert_matrix_core(matrix) }
}

/// Resolves an exported `d2d1.dll` function pointer (`u64`) by symbol name.
#[must_use]
pub fn lookup_export(sym: &str) -> Option<u64> {
    match sym {
        "D2D1CreateFactory" => Some(hle_d2d1_create_factory as *const () as usize as u64),
        "D2D1MakeRotateMatrix" => Some(hle_d2d1_make_rotate_matrix as *const () as usize as u64),
        "D2D1MakeSkewMatrix" => Some(hle_d2d1_make_skew_matrix as *const () as usize as u64),
        "D2D1IsMatrixInvertible" => {
            Some(hle_d2d1_is_matrix_invertible as *const () as usize as u64)
        }
        "D2D1InvertMatrix" => Some(hle_d2d1_invert_matrix as *const () as usize as u64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
        unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi {
        ($($tt:tt)*) => { unsafe extern "win64" $($tt)* };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi {
        ($($tt:tt)*) => { unsafe extern "system" $($tt)* };
    }

    unsafe fn release(obj: *mut c_void) -> u32 {
        let f: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(obj, 2) };
        unsafe { f(obj) }
    }

    fn pixel_at(pixels: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * w + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    }

    #[test]
    fn factory_creation_and_math_helpers() {
        assert!(lookup_win64_os_export("d2d1.dll", "D2D1CreateFactory").is_some());
        assert!(lookup_win64_os_export("d2d1.dll", "D2D1MakeRotateMatrix").is_some());
        assert!(lookup_win64_os_export("d2d1.dll", "D2D1MakeSkewMatrix").is_some());
        assert!(lookup_win64_os_export("d2d1.dll", "D2D1IsMatrixInvertible").is_some());
        assert!(lookup_win64_os_export("d2d1.dll", "D2D1InvertMatrix").is_some());

        let mut fac: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!fac.is_null());

        let mut dpi_x = 0.0f32;
        let mut dpi_y = 0.0f32;
        let get_dpi: abi!(fn(*mut c_void, *mut f32, *mut f32)) = unsafe { vslot(fac, 4) };
        unsafe { get_dpi(fac, &mut dpi_x, &mut dpi_y) };
        assert_eq!((dpi_x, dpi_y), (96.0, 96.0));

        // QI for ID2D1Factory1 succeeds
        let qi: abi!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { vslot(fac, 0) };
        let mut fac1: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { qi(fac, &IID_ID2D1_FACTORY1, &mut fac1) }, S_OK);
        assert_eq!(unsafe { release(fac1) }, 1);
        assert_eq!(unsafe { release(fac) }, 0);

        // Rotate matrix 90 degrees around (10, 20)
        let mut rot = D2d1Matrix3x2F::default();
        unsafe { hle_d2d1_make_rotate_matrix(90.0, D2d1Point2F { x: 10.0, y: 20.0 }, &mut rot) };
        let p = rot.transform_point(D2d1Point2F { x: 15.0, y: 20.0 });
        assert!((p.x - 10.0).abs() < 1e-4 && (p.y - 25.0).abs() < 1e-4);

        // Skew matrix
        let mut skew = D2d1Matrix3x2F::default();
        unsafe { hle_d2d1_make_skew_matrix(45.0, 0.0, D2d1Point2F { x: 0.0, y: 0.0 }, &mut skew) };
        assert!((skew.m21 - 1.0).abs() < 1e-4);

        // Invertible roundtrip
        let mut inv = rot;
        assert_eq!(unsafe { hle_d2d1_is_matrix_invertible(&inv) }, 1);
        assert_eq!(unsafe { hle_d2d1_invert_matrix(&mut inv) }, 1);
        let id = rot.multiply(&inv);
        assert!((id.m11 - 1.0).abs() < 1e-4 && (id.m22 - 1.0).abs() < 1e-4);
        assert!(id.dx.abs() < 1e-4 && id.dy.abs() < 1e-4);

        // Singular matrix returns 0
        let mut singular = D2d1Matrix3x2F {
            m11: 1.0,
            m12: 2.0,
            m21: 2.0,
            m22: 4.0,
            dx: 5.0,
            dy: 6.0,
        };
        assert_eq!(unsafe { hle_d2d1_is_matrix_invertible(&singular) }, 0);
        assert_eq!(unsafe { hle_d2d1_invert_matrix(&mut singular) }, 0);
    }

    #[test]
    fn hwnd_rt_primitives_clip_transform_and_bitmap() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );

        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: 0x12340usize as *mut c_void,
            pixel_size: D2d1SizeU {
                width: 64,
                height: 64,
            },
            present_options: 0,
        };
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let mut red_brush: *mut c_void = ptr::null_mut();
        let mut green_brush: *mut c_void = ptr::null_mut();
        let mut blue_brush: *mut c_void = ptr::null_mut();
        let red = D2d1ColorF {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let green = D2d1ColorF {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 1.0,
        };
        let blue = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 1.0,
            a: 1.0,
        };
        assert_eq!(
            unsafe { create_solid(rt, &red, ptr::null(), &mut red_brush) },
            S_OK
        );
        assert_eq!(
            unsafe { create_solid(rt, &green, ptr::null(), &mut green_brush) },
            S_OK
        );
        assert_eq!(
            unsafe { create_solid(rt, &blue, ptr::null(), &mut blue_brush) },
            S_OK
        );

        // Create a 2x2 opaque white BGRA bitmap
        let bmp_data = [255u8; 2 * 2 * 4];
        let create_bmp: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    rt,
                    D2d1SizeU {
                        width: 2,
                        height: 2,
                    },
                    bmp_data.as_ptr().cast(),
                    8,
                    ptr::null(),
                    &mut bmp,
                )
            },
            S_OK
        );

        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let fill_ellipse: abi!(fn(*mut c_void, *const D2d1Ellipse, *mut c_void)) =
            unsafe { vslot(rt, 21) };
        let draw_line: abi!(
            fn(*mut c_void, D2d1Point2F, D2d1Point2F, *mut c_void, f32, *mut c_void)
        ) = unsafe { vslot(rt, 15) };
        let draw_bmp: abi!(
            fn(*mut c_void, *mut c_void, *const D2d1RectF, f32, u32, *const D2d1RectF)
        ) = unsafe { vslot(rt, 26) };
        let push_clip: abi!(fn(*mut c_void, *const D2d1RectF, u32)) = unsafe { vslot(rt, 45) };
        let pop_clip: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 46) };
        let set_xform: abi!(fn(*mut c_void, *const D2d1Matrix3x2F)) = unsafe { vslot(rt, 30) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };

        let bg = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &bg);
            // Red rect [4,4]-[20,20] clipped to [4,4]-[12,20]
            push_clip(
                rt,
                &D2d1RectF {
                    left: 4.0,
                    top: 4.0,
                    right: 12.0,
                    bottom: 20.0,
                },
                0,
            );
            fill_rect(
                rt,
                &D2d1RectF {
                    left: 4.0,
                    top: 4.0,
                    right: 20.0,
                    bottom: 20.0,
                },
                red_brush,
            );
            pop_clip(rt);

            // Green ellipse centered at (40, 16) radius 8
            fill_ellipse(
                rt,
                &D2d1Ellipse {
                    point: D2d1Point2F { x: 40.0, y: 16.0 },
                    radius_x: 8.0,
                    radius_y: 8.0,
                },
                green_brush,
            );

            // Blue line with translation transform (0, 30) -> y=35
            let shift = D2d1Matrix3x2F {
                dx: 0.0,
                dy: 30.0,
                ..D2d1Matrix3x2F::identity()
            };
            set_xform(rt, &shift);
            draw_line(
                rt,
                D2d1Point2F { x: 4.0, y: 5.0 },
                D2d1Point2F { x: 30.0, y: 5.0 },
                blue_brush,
                3.0,
                ptr::null_mut(),
            );
            set_xform(rt, &D2d1Matrix3x2F::identity());

            // White bitmap at [40, 40]-[50, 50]
            draw_bmp(
                rt,
                bmp,
                &D2d1RectF {
                    left: 40.0,
                    top: 40.0,
                    right: 50.0,
                    bottom: 50.0,
                },
                1.0,
                D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
                ptr::null(),
            );
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }

        let (w, h, _fmt, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!((w, h), (64, 64));
        // Inside clipped red rect (BGRA)
        assert_eq!(pixel_at(&px, w, 8, 10), [0, 0, 255, 255]);
        // Outside clip region stays black
        assert_eq!(pixel_at(&px, w, 16, 10), [0, 0, 0, 255]);
        // Inside green ellipse
        assert_eq!(pixel_at(&px, w, 40, 16), [0, 255, 0, 255]);
        // Outside ellipse corner
        assert_eq!(pixel_at(&px, w, 48, 24), [0, 0, 0, 255]);
        // Transformed blue line at y=35
        assert_eq!(pixel_at(&px, w, 15, 35), [255, 0, 0, 255]);
        // Drawn white bitmap
        assert_eq!(pixel_at(&px, w, 45, 45), [255, 255, 255, 255]);

        unsafe {
            release(bmp);
            release(red_brush);
            release(green_brush);
            release(blue_brush);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn path_geometry_fill_bounds_and_contains() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_path: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(fac, 10) };
        let mut path: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_path(fac, &mut path) }, S_OK);

        let open: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(path, 17) };
        let mut sink: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { open(path, &mut sink) }, S_OK);

        let begin_fig: abi!(fn(*mut c_void, D2d1Point2F, u32)) = unsafe { vslot(sink, 5) };
        let add_line: abi!(fn(*mut c_void, D2d1Point2F)) = unsafe { vslot(sink, 10) };
        let end_fig: abi!(fn(*mut c_void, u32)) = unsafe { vslot(sink, 8) };
        let close: abi!(fn(*mut c_void) -> i32) = unsafe { vslot(sink, 9) };
        unsafe {
            begin_fig(
                sink,
                D2d1Point2F { x: 10.0, y: 10.0 },
                D2D1_FIGURE_BEGIN_FILLED,
            );
            add_line(sink, D2d1Point2F { x: 50.0, y: 10.0 });
            add_line(sink, D2d1Point2F { x: 30.0, y: 50.0 });
            end_fig(sink, D2D1_FIGURE_END_CLOSED);
            assert_eq!(close(sink), S_OK);
        }

        let get_bounds: abi!(fn(*mut c_void, *const D2d1Matrix3x2F, *mut D2d1RectF) -> i32) =
            unsafe { vslot(path, 4) };
        let mut bounds = D2d1RectF::default();
        assert_eq!(unsafe { get_bounds(path, ptr::null(), &mut bounds) }, S_OK);
        assert_eq!(bounds.left, 10.0);
        assert_eq!(bounds.top, 10.0);
        assert_eq!(bounds.right, 50.0);
        assert_eq!(bounds.bottom, 50.0);

        let fill_contains: abi!(
            fn(*mut c_void, D2d1Point2F, *const D2d1Matrix3x2F, f32, *mut i32) -> i32
        ) = unsafe { vslot(path, 7) };
        let mut inside = 0i32;
        let mut outside = 0i32;
        assert_eq!(
            unsafe {
                fill_contains(
                    path,
                    D2d1Point2F { x: 30.0, y: 25.0 },
                    ptr::null(),
                    0.25,
                    &mut inside,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                fill_contains(
                    path,
                    D2d1Point2F { x: 12.0, y: 45.0 },
                    ptr::null(),
                    0.25,
                    &mut outside,
                )
            },
            S_OK
        );
        assert_eq!(inside, 1);
        assert_eq!(outside, 0);

        // Render triangle into a 64x64 target
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        let hp = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 64,
                height: 64,
            },
            present_options: 0,
        };
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &D2d1RenderTargetProperties::default(), &hp, &mut rt) },
            S_OK
        );
        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let mut brush: *mut c_void = ptr::null_mut();
        let c = D2d1ColorF {
            r: 1.0,
            g: 1.0,
            b: 0.0,
            a: 1.0,
        };
        assert_eq!(
            unsafe { create_solid(rt, &c, ptr::null(), &mut brush) },
            S_OK
        );
        let fill_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void)) =
            unsafe { vslot(rt, 23) };
        unsafe { fill_geo(rt, path, brush, ptr::null_mut()) };

        let (w, _h, _f, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px, w, 30, 25), [0, 255, 255, 255]);
        assert_eq!(pixel_at(&px, w, 12, 45), [0, 0, 0, 0]);

        unsafe {
            release(brush);
            release(rt);
            release(sink);
            release(path);
            release(fac);
        }
    }

    #[test]
    fn compatible_rt_get_bitmap_copy_memory_and_linear_gradient() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        let hp = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 32,
                height: 16,
            },
            present_options: 0,
        };
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &D2d1RenderTargetProperties::default(), &hp, &mut rt) },
            S_OK
        );

        let create_compat: abi!(
            fn(
                *mut c_void,
                *const D2d1SizeF,
                *const D2d1SizeU,
                *const D2d1PixelFormat,
                u32,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 12) };
        let mut crt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_compat(rt, ptr::null(), ptr::null(), ptr::null(), 0, &mut crt,) },
            S_OK
        );

        // Linear gradient from black (x=0) to white (x=32)
        let stops = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let create_gsc: abi!(
            fn(*mut c_void, *const D2d1GradientStop, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(crt, 9) };
        let mut gsc: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_gsc(
                    crt,
                    stops.as_ptr(),
                    2,
                    D2D1_GAMMA_2_2,
                    D2D1_EXTEND_MODE_CLAMP,
                    &mut gsc,
                )
            },
            S_OK
        );

        let create_lgb: abi!(
            fn(
                *mut c_void,
                *const D2d1LinearGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(crt, 10) };
        let mut lgb: *mut c_void = ptr::null_mut();
        let lgp = D2d1LinearGradientBrushProperties {
            start_point: D2d1Point2F { x: 0.0, y: 0.0 },
            end_point: D2d1Point2F { x: 32.0, y: 0.0 },
        };
        assert_eq!(
            unsafe { create_lgb(crt, &lgp, ptr::null(), gsc, &mut lgb) },
            S_OK
        );

        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(crt, 17) };
        unsafe {
            fill_rect(
                crt,
                &D2d1RectF {
                    left: 0.0,
                    top: 0.0,
                    right: 32.0,
                    bottom: 16.0,
                },
                lgb,
            );
        }

        let (w, _h, _f, px) = unsafe { read_render_target_pixels(crt) }.unwrap();
        let mid = pixel_at(&px, w, 16, 8);
        assert!(
            (mid[0] as i32 - 131).abs() <= 4
                && (mid[1] as i32 - 131).abs() <= 4
                && (mid[2] as i32 - 131).abs() <= 4
                && mid[3] == 255,
            "unexpected midpoint pixel {mid:?}"
        );

        let get_bmp: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(crt, 57) };
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_bmp(crt, &mut bmp) }, S_OK);
        let copy_mem: abi!(fn(*mut c_void, *const D2d1RectU, *const c_void, u32) -> i32) =
            unsafe { vslot(bmp, 10) };
        let red_px = [0u8, 0, 255, 255];
        assert_eq!(
            unsafe {
                copy_mem(
                    bmp,
                    &D2d1RectU {
                        left: 0,
                        top: 0,
                        right: 1,
                        bottom: 1,
                    },
                    red_px.as_ptr().cast(),
                    4,
                )
            },
            S_OK
        );
        let (_w, _h, _f, px2) = unsafe { read_render_target_pixels(crt) }.unwrap();
        assert_eq!(pixel_at(&px2, w, 0, 0), [0, 0, 255, 255]);

        unsafe {
            release(bmp);
            release(lgb);
            release(gsc);
            release(crt);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn draw_text_layout_wrap_clip_and_glyph_run() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let w = 240u32;
        let h = 140u32;
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: 0x20000 as *mut c_void,
            pixel_size: D2d1SizeU {
                width: w,
                height: h,
            },
            present_options: 0,
        };
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let red = D2d1ColorF {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let mut brush: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_solid(rt, &red, ptr::null(), &mut brush) },
            S_OK
        );

        let mut dw_fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::dwrite_com::hle_dwrite_create_factory(
                    crate::dwrite_com::DWRITE_FACTORY_TYPE_SHARED,
                    &crate::dwrite_com::IID_IDWRITE_FACTORY,
                    &mut dw_fac,
                )
            },
            S_OK
        );
        let create_tf: abi!(
            fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(dw_fac, 15) };
        let create_tl: abi!(
            fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(dw_fac, 18) };
        let fam_w: Vec<u16> = "AnotherLayer Sans\0".encode_utf16().collect();
        let loc_w: Vec<u16> = "en-us\0".encode_utf16().collect();
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    dw_fac,
                    fam_w.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    24.0,
                    loc_w.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );

        let begin: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let end: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let draw_text: abi!(
            fn(*mut c_void, *const u16, u32, *mut c_void, *const D2d1RectF, *mut c_void, u32, u32)
        ) = unsafe { vslot(rt, 27) };
        let draw_tl: abi!(fn(*mut c_void, D2d1Point2F, *mut c_void, *mut c_void, u32)) =
            unsafe { vslot(rt, 28) };
        let push_clip: abi!(fn(*mut c_void, *const D2d1RectF, u32)) = unsafe { vslot(rt, 45) };
        let pop_clip: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 46) };

        let bg = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let is_redish = |p: [u8; 4]| p[2] > 0 && p[0] == 0 && p[1] == 0; // BGRA8

        // 1. DrawText multi-line rendering inside layout rect leaves exterior untouched.
        let txt1: Vec<u16> = "HI\nOK".encode_utf16().collect();
        let lr = D2d1RectF {
            left: 16.0,
            top: 12.0,
            right: 140.0,
            bottom: 120.0,
        };
        unsafe {
            begin(rt);
            clear(rt, &bg);
            // Null safety smoke checks
            draw_text(rt, ptr::null(), 4, tf, &lr, brush, 0, 0);
            draw_text(
                rt,
                txt1.as_ptr(),
                txt1.len() as u32,
                tf,
                ptr::null(),
                brush,
                0,
                0,
            );
            draw_tl(
                rt,
                D2d1Point2F { x: 0.0, y: 0.0 },
                ptr::null_mut(),
                brush,
                0,
            );
            draw_text(
                rt,
                txt1.as_ptr(),
                txt1.len() as u32,
                tf,
                &lr,
                brush,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                0,
            );
            assert_eq!(end(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let mut min_y = u32::MAX;
        let mut max_y = 0u32;
        let mut line1_hits = 0usize;
        let mut line2_hits = 0usize;
        for y in 0..h {
            for x in 0..w {
                let p = pixel_at(&px, w, x, y);
                if is_redish(p) {
                    assert!(
                        (16..140).contains(&x) && (12..120).contains(&y),
                        "pixel ({x},{y}) escaped layout rect"
                    );
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    if y < 34 {
                        line1_hits += 1;
                    } else if y >= 36 {
                        line2_hits += 1;
                    }
                }
            }
        }
        assert!(line1_hits > 0 && line2_hits > 0 && max_y > min_y + 20);
        // Background outside layout rect untouched
        assert_eq!(pixel_at(&px, w, 0, 0), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&px, w, 239, 139), [0, 0, 0, 255]);

        // 2. DrawTextLayout with PushAxisAlignedClip prevents drawing past clip right edge.
        let txt2: Vec<u16> = "ABCDEF".encode_utf16().collect();
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    dw_fac,
                    txt2.as_ptr(),
                    txt2.len() as u32,
                    tf,
                    200.0,
                    100.0,
                    &mut tl,
                )
            },
            S_OK
        );
        let clip = D2d1RectF {
            left: 10.0,
            top: 10.0,
            right: 45.0,
            bottom: 80.0,
        };
        unsafe {
            begin(rt);
            clear(rt, &bg);
            push_clip(rt, &clip, 0);
            draw_tl(rt, D2d1Point2F { x: 10.0, y: 12.0 }, tl, brush, 0);
            pop_clip(rt);
            assert_eq!(end(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px2) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let mut inside_hits = 0usize;
        for y in 0..h {
            for x in 0..w {
                if is_redish(pixel_at(&px2, w, x, y)) {
                    assert!(
                        (10..45).contains(&x) && (10..80).contains(&y),
                        "clipped text leaked to ({x},{y})"
                    );
                    inside_hits += 1;
                }
            }
        }
        assert!(inside_hits > 0);

        unsafe {
            release(tl);
            release(tf);
            release(dw_fac);
            release(brush);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn d2d1_create_factory_routes_factory2_and_factory3_to_d3d11on12_bridge() {
        for iid in [
            crate::d3d11on12_d2d::IID_ID2D1_FACTORY2,
            crate::d3d11on12_d2d::IID_ID2D1_FACTORY3,
        ] {
            let mut fac: *mut c_void = ptr::null_mut();
            let hr = unsafe { hle_d2d1_create_factory(0, &iid, ptr::null(), &mut fac) };
            assert_eq!(hr, S_OK, "ID2D1Factory2/3 must succeed for D3D11On12 apps");
            assert!(!fac.is_null());

            // Verify the returned object implements IUnknown::QueryInterface for IID_ID2D1_FACTORY3
            // and releases cleanly with zero leaks.
            let vtbl = unsafe { *(fac as *const *const usize) };
            #[cfg(target_arch = "x86_64")]
            type QiFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type QiFn =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type RelFn = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type RelFn = unsafe extern "system" fn(*mut c_void) -> u32;
            let qi: QiFn = unsafe { std::mem::transmute(*vtbl) };
            let rel: RelFn = unsafe { std::mem::transmute(*vtbl.add(2)) };

            let mut fac3: *mut c_void = ptr::null_mut();
            assert_eq!(
                unsafe { qi(fac, &crate::d3d11on12_d2d::IID_ID2D1_FACTORY3, &mut fac3) },
                S_OK
            );
            assert!(!fac3.is_null());
            unsafe {
                rel(fac3);
                rel(fac);
            }
        }
    }

    #[test]
    fn linear_and_radial_gradients_extend_modes_and_gamma() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        let hp = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 80,
                height: 80,
            },
            present_options: 0,
        };
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &D2d1RenderTargetProperties::default(), &hp, &mut rt) },
            S_OK
        );

        let create_gsc: abi!(
            fn(*mut c_void, *const D2d1GradientStop, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 9) };
        let create_lgb: abi!(
            fn(
                *mut c_void,
                *const D2d1LinearGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 10) };
        let create_rgb: abi!(
            fn(
                *mut c_void,
                *const D2d1RadialGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 11) };
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };

        let stops_rb = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];

        // 1. Test CLAMP, WRAP, MIRROR extend modes on linear gradient from x=20..40.
        let full = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 80.0,
            bottom: 10.0,
        };
        let lgp = D2d1LinearGradientBrushProperties {
            start_point: D2d1Point2F { x: 20.0, y: 0.0 },
            end_point: D2d1Point2F { x: 40.0, y: 0.0 },
        };
        for (mode, expect_x45_r_gt_b, expect_x5_r_gt_b) in [
            (D2D1_EXTEND_MODE_CLAMP, false, true),
            // t(45.5) = 1.275 -> wrap: 0.275 (red > blue); t(5.5) = -0.725 -> wrap: 0.275 (red > blue)
            (D2D1_EXTEND_MODE_WRAP, true, true),
            // t(45.5) = 1.275 -> mirror: 0.725 (blue > red); t(5.5) = -0.725 -> mirror: 0.725 (blue > red)
            (D2D1_EXTEND_MODE_MIRROR, false, false),
        ] {
            let mut gsc: *mut c_void = ptr::null_mut();
            let mut lgb: *mut c_void = ptr::null_mut();
            assert_eq!(
                unsafe { create_gsc(rt, stops_rb.as_ptr(), 2, D2D1_GAMMA_2_2, mode, &mut gsc) },
                S_OK
            );
            assert_eq!(
                unsafe { create_lgb(rt, &lgp, ptr::null(), gsc, &mut lgb) },
                S_OK
            );
            unsafe {
                clear(rt, &D2d1ColorF::default());
                fill_rect(rt, &full, lgb);
            }
            let (w, _, _, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
            let p_before = pixel_at(&px, w, 5, 5);
            let p_after = pixel_at(&px, w, 45, 5);
            // BGRA8: p[2] is red, p[0] is blue
            assert_eq!(
                p_after[2] > p_after[0],
                expect_x45_r_gt_b,
                "mode={mode} x=45 pixel={p_after:?}"
            );
            assert_eq!(
                p_before[2] > p_before[0],
                expect_x5_r_gt_b,
                "mode={mode} x=5 pixel={p_before:?}"
            );
            unsafe {
                release(lgb);
                release(gsc);
            }
        }

        // 2. Test D2D1_GAMMA_1_0 produces brighter midpoint than sRGB interpolation.
        let stops_bw = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let mut gsc_lin: *mut c_void = ptr::null_mut();
        let mut lgb_lin: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_gsc(
                    rt,
                    stops_bw.as_ptr(),
                    2,
                    D2D1_GAMMA_1_0,
                    D2D1_EXTEND_MODE_CLAMP,
                    &mut gsc_lin,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                create_lgb(
                    rt,
                    &D2d1LinearGradientBrushProperties {
                        start_point: D2d1Point2F { x: 0.0, y: 0.0 },
                        end_point: D2d1Point2F { x: 40.0, y: 0.0 },
                    },
                    ptr::null(),
                    gsc_lin,
                    &mut lgb_lin,
                )
            },
            S_OK
        );
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_rect(
                rt,
                &D2d1RectF {
                    left: 0.0,
                    top: 0.0,
                    right: 40.0,
                    bottom: 8.0,
                },
                lgb_lin,
            );
        }
        let (w, _, _, px_lin) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let mid_lin = pixel_at(&px_lin, w, 20, 4);
        assert!(
            mid_lin[0] >= 180 && mid_lin[0] <= 200,
            "GAMMA_1_0 midpoint should be ~188 in sRGB, got {mid_lin:?}"
        );

        // 3. Test ID2D1RadialGradientBrush QI, getters/setters, concentric & offset focal point.
        let mut gsc_rad: *mut c_void = ptr::null_mut();
        let mut rgb: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_gsc(
                    rt,
                    stops_rb.as_ptr(),
                    2,
                    D2D1_GAMMA_2_2,
                    D2D1_EXTEND_MODE_CLAMP,
                    &mut gsc_rad,
                )
            },
            S_OK
        );
        let rgp = D2d1RadialGradientBrushProperties {
            center: D2d1Point2F { x: 40.0, y: 40.0 },
            gradient_origin_offset: D2d1Point2F { x: 0.0, y: 0.0 },
            radius_x: 20.0,
            radius_y: 20.0,
        };
        assert_eq!(
            unsafe { create_rgb(rt, &rgp, ptr::null(), gsc_rad, &mut rgb) },
            S_OK
        );

        let qi: abi!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { vslot(rgb, 0) };
        let mut rgb_q: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(rgb, &IID_ID2D1_RADIAL_GRADIENT_BRUSH, &mut rgb_q) },
            S_OK
        );
        unsafe { release(rgb_q) };

        let set_offset: abi!(fn(*mut c_void, D2d1Point2F)) = unsafe { vslot(rgb, 9) };
        let get_rx: abi!(fn(*mut c_void) -> f32) = unsafe { vslot(rgb, 14) };
        let get_ry: abi!(fn(*mut c_void) -> f32) = unsafe { vslot(rgb, 15) };
        let get_stops: abi!(fn(*mut c_void, *mut *mut c_void)) = unsafe { vslot(rgb, 16) };
        assert_eq!(unsafe { get_rx(rgb) }, 20.0);
        assert_eq!(unsafe { get_ry(rgb) }, 20.0);
        let mut gsc_out: *mut c_void = ptr::null_mut();
        unsafe { get_stops(rgb, &mut gsc_out) };
        assert!(!gsc_out.is_null());
        unsafe { release(gsc_out) };

        // Concentric radial render
        let canvas = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 80.0,
            bottom: 80.0,
        };
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_rect(rt, &canvas, rgb);
        }
        let (w, _, _, px_rad) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let c_px = pixel_at(&px_rad, w, 40, 40);
        let m_px = pixel_at(&px_rad, w, 50, 40);
        let e_px = pixel_at(&px_rad, w, 65, 40);
        assert!(
            c_px[2] > 240 && c_px[0] < 15,
            "radial center should be red, got {c_px:?}"
        );
        assert!(
            m_px[2] > 100 && m_px[0] > 100,
            "radial midpoint should blend red/blue, got {m_px:?}"
        );
        assert!(
            e_px[0] > 250 && e_px[2] == 0,
            "radial outside should clamp to blue, got {e_px:?}"
        );

        // Offset focal point shifts peak red to (50, 40)
        unsafe {
            set_offset(rgb, D2d1Point2F { x: 10.0, y: 0.0 });
            clear(rt, &D2d1ColorF::default());
            fill_rect(rt, &canvas, rgb);
        }
        let (w, _, _, px_off) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let focal_px = pixel_at(&px_off, w, 50, 40);
        let center_px = pixel_at(&px_off, w, 40, 40);
        assert!(
            focal_px[2] > center_px[2],
            "offset focal point ({focal_px:?}) must be redder than center ({center_px:?})"
        );

        unsafe {
            release(rgb);
            release(gsc_rad);
            release(lgb_lin);
            release(gsc_lin);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn path_geometry_bezier_even_odd_hole_winding_and_stroke() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_path: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(fac, 10) };
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        let hp = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 80,
                height: 80,
            },
            present_options: 0,
        };
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &D2d1RenderTargetProperties::default(), &hp, &mut rt) },
            S_OK
        );
        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let mut green: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_solid(
                    rt,
                    &D2d1ColorF {
                        r: 0.0,
                        g: 1.0,
                        b: 0.0,
                        a: 1.0,
                    },
                    ptr::null(),
                    &mut green,
                )
            },
            S_OK
        );
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let fill_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void)) =
            unsafe { vslot(rt, 23) };
        let draw_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, f32, *mut c_void)) =
            unsafe { vslot(rt, 22) };
        let fill_rrect: abi!(fn(*mut c_void, *const D2d1RoundedRect, *mut c_void)) =
            unsafe { vslot(rt, 19) };

        let build_donut = |fill_mode: u32, reverse_inner: bool| -> *mut c_void {
            let mut path: *mut c_void = ptr::null_mut();
            assert_eq!(unsafe { create_path(fac, &mut path) }, S_OK);
            let open: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(path, 17) };
            let mut sink: *mut c_void = ptr::null_mut();
            assert_eq!(unsafe { open(path, &mut sink) }, S_OK);
            let set_fm: abi!(fn(*mut c_void, u32)) = unsafe { vslot(sink, 3) };
            let begin_fig: abi!(fn(*mut c_void, D2d1Point2F, u32)) = unsafe { vslot(sink, 5) };
            let add_line: abi!(fn(*mut c_void, D2d1Point2F)) = unsafe { vslot(sink, 10) };
            let end_fig: abi!(fn(*mut c_void, u32)) = unsafe { vslot(sink, 8) };
            let close: abi!(fn(*mut c_void) -> i32) = unsafe { vslot(sink, 9) };
            unsafe {
                set_fm(sink, fill_mode);
                // Outer CW square [10..70, 10..70]
                begin_fig(
                    sink,
                    D2d1Point2F { x: 10.0, y: 10.0 },
                    D2D1_FIGURE_BEGIN_FILLED,
                );
                add_line(sink, D2d1Point2F { x: 70.0, y: 10.0 });
                add_line(sink, D2d1Point2F { x: 70.0, y: 70.0 });
                add_line(sink, D2d1Point2F { x: 10.0, y: 70.0 });
                end_fig(sink, D2D1_FIGURE_END_CLOSED);
                // Inner square [25..55, 25..55]
                begin_fig(
                    sink,
                    D2d1Point2F { x: 25.0, y: 25.0 },
                    D2D1_FIGURE_BEGIN_FILLED,
                );
                if reverse_inner {
                    add_line(sink, D2d1Point2F { x: 25.0, y: 55.0 });
                    add_line(sink, D2d1Point2F { x: 55.0, y: 55.0 });
                    add_line(sink, D2d1Point2F { x: 55.0, y: 25.0 });
                } else {
                    add_line(sink, D2d1Point2F { x: 55.0, y: 25.0 });
                    add_line(sink, D2d1Point2F { x: 55.0, y: 55.0 });
                    add_line(sink, D2d1Point2F { x: 25.0, y: 55.0 });
                }
                end_fig(sink, D2D1_FIGURE_END_CLOSED);
                assert_eq!(close(sink), S_OK);
                release(sink);
            }
            path
        };

        // EVEN_ODD with same-direction inner square -> hole!
        let donut_eo = build_donut(D2D1_FILL_MODE_ALTERNATE, false);
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_geo(rt, donut_eo, green, ptr::null_mut());
        }
        let (w, _, _, px_eo) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_eo, w, 15, 40), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&px_eo, w, 40, 40), [0, 0, 0, 0]);

        // WINDING with same-direction inner square -> solid!
        let donut_w_solid = build_donut(D2D1_FILL_MODE_WINDING, false);
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_geo(rt, donut_w_solid, green, ptr::null_mut());
        }
        let (_, _, _, px_ws) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_ws, w, 15, 40), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&px_ws, w, 40, 40), [0, 255, 0, 255]);

        // WINDING with reversed inner square -> hole!
        let donut_w_hole = build_donut(D2D1_FILL_MODE_WINDING, true);
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_geo(rt, donut_w_hole, green, ptr::null_mut());
        }
        let (_, _, _, px_wh) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_wh, w, 15, 40), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&px_wh, w, 40, 40), [0, 0, 0, 0]);

        // Cubic Bezier + quadratic Bezier + arc stroke & fill check.
        let mut curve: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_path(fac, &mut curve) }, S_OK);
        let open: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(curve, 17) };
        let mut sink: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { open(curve, &mut sink) }, S_OK);
        let begin_fig: abi!(fn(*mut c_void, D2d1Point2F, u32)) = unsafe { vslot(sink, 5) };
        let add_bezier: abi!(fn(*mut c_void, *const D2d1BezierSegment)) =
            unsafe { vslot(sink, 11) };
        let add_qbezier: abi!(fn(*mut c_void, *const D2d1QuadraticBezierSegment)) =
            unsafe { vslot(sink, 12) };
        let add_arc: abi!(fn(*mut c_void, *const D2d1ArcSegment)) = unsafe { vslot(sink, 14) };
        let end_fig: abi!(fn(*mut c_void, u32)) = unsafe { vslot(sink, 8) };
        let close: abi!(fn(*mut c_void) -> i32) = unsafe { vslot(sink, 9) };
        unsafe {
            begin_fig(
                sink,
                D2d1Point2F { x: 10.0, y: 40.0 },
                D2D1_FIGURE_BEGIN_FILLED,
            );
            add_bezier(
                sink,
                &D2d1BezierSegment {
                    point1: D2d1Point2F { x: 20.0, y: 10.0 },
                    point2: D2d1Point2F { x: 60.0, y: 10.0 },
                    point3: D2d1Point2F { x: 70.0, y: 40.0 },
                },
            );
            add_qbezier(
                sink,
                &D2d1QuadraticBezierSegment {
                    point1: D2d1Point2F { x: 40.0, y: 70.0 },
                    point2: D2d1Point2F { x: 10.0, y: 40.0 },
                },
            );
            add_arc(
                sink,
                &D2d1ArcSegment {
                    point: D2d1Point2F { x: 20.0, y: 40.0 },
                    size: D2d1SizeF {
                        width: 5.0,
                        height: 5.0,
                    },
                    rotation_angle: 0.0,
                    sweep_direction: 1,
                    arc_size: 0,
                },
            );
            end_fig(sink, D2D1_FIGURE_END_CLOSED);
            assert_eq!(close(sink), S_OK);
            release(sink);

            clear(rt, &D2d1ColorF::default());
            draw_geo(rt, curve, green, 3.0, ptr::null_mut());
        }
        let (_, _, _, px_cs) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let stroke_hits = px_cs.chunks_exact(4).filter(|p| p[1] > 0).count();
        assert!(stroke_hits > 100, "bezier stroke drew too few pixels");

        // Anti-aliased rounded rect corner produces fractional alpha on curved edge.
        unsafe {
            clear(rt, &D2d1ColorF::default());
            fill_rrect(
                rt,
                &D2d1RoundedRect {
                    rect: D2d1RectF {
                        left: 10.0,
                        top: 10.0,
                        right: 50.0,
                        bottom: 50.0,
                    },
                    radius_x: 12.0,
                    radius_y: 12.0,
                },
                green,
            );
        }
        let (_, _, _, px_rr) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let partial_aa = px_rr
            .chunks_exact(4)
            .filter(|p| p[3] > 0 && p[3] < 255)
            .count();
        assert!(
            partial_aa > 8,
            "rounded rect should have anti-aliased edge pixels"
        );
        assert_eq!(pixel_at(&px_rr, w, 30, 30), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&px_rr, w, 10, 10), [0, 0, 0, 0]);

        unsafe {
            release(curve);
            release(donut_w_hole);
            release(donut_w_solid);
            release(donut_eo);
            release(green);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn affine_transform_nested_clip_and_bitmap_opacity() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        let hp = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 80,
                height: 80,
            },
            present_options: 0,
        };
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &D2d1RenderTargetProperties::default(), &hp, &mut rt) },
            S_OK
        );
        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let mut red: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_solid(
                    rt,
                    &D2d1ColorF {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    },
                    ptr::null(),
                    &mut red,
                )
            },
            S_OK
        );
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let push_clip: abi!(fn(*mut c_void, *const D2d1RectF, u32)) = unsafe { vslot(rt, 45) };
        let pop_clip: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 46) };
        let set_xform: abi!(fn(*mut c_void, *const D2d1Matrix3x2F)) = unsafe { vslot(rt, 30) };
        let get_xform: abi!(fn(*mut c_void, *mut D2d1Matrix3x2F)) = unsafe { vslot(rt, 31) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let create_bmp: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let draw_bmp: abi!(
            fn(*mut c_void, *mut c_void, *const D2d1RectF, f32, u32, *const D2d1RectF)
        ) = unsafe { vslot(rt, 26) };

        let black = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let full = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 80.0,
            bottom: 80.0,
        };

        // 1. Nested clips intersect cleanly: [10..50, 10..50] ∩ [30..80, 0..40] = [30..50, 10..40]
        unsafe {
            clear(rt, &black);
            push_clip(
                rt,
                &D2d1RectF {
                    left: 10.0,
                    top: 10.0,
                    right: 50.0,
                    bottom: 50.0,
                },
                0,
            );
            push_clip(
                rt,
                &D2d1RectF {
                    left: 30.0,
                    top: 0.0,
                    right: 80.0,
                    bottom: 40.0,
                },
                0,
            );
            fill_rect(rt, &full, red);
            // Disjoint 3rd clip blocks everything
            push_clip(
                rt,
                &D2d1RectF {
                    left: 60.0,
                    top: 60.0,
                    right: 75.0,
                    bottom: 75.0,
                },
                0,
            );
            pop_clip(rt);
            pop_clip(rt);
            pop_clip(rt);
        }
        let (w, h, _, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        for y in 0..h {
            for x in 0..w {
                let p = pixel_at(&px, w, x, y);
                let in_inter = (30..50).contains(&x) && (10..40).contains(&y);
                if in_inter {
                    assert_eq!(p, [0, 0, 255, 255], "expected red at ({x},{y})");
                } else {
                    assert_eq!(p, [0, 0, 0, 255], "clip leak at ({x},{y})");
                }
            }
        }

        // 2. Rotation + translation round-trip and scaled bitmap with 0.5 opacity.
        let rot = D2d1Matrix3x2F::rotation(90.0, D2d1Point2F { x: 40.0, y: 40.0 });
        unsafe { set_xform(rt, &rot) };
        let mut got = D2d1Matrix3x2F::default();
        unsafe { get_xform(rt, &mut got) };
        assert!((got.m11 - rot.m11).abs() < 1e-4 && (got.m12 - rot.m12).abs() < 1e-4);

        let white_px = [255u8; 2 * 2 * 4];
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    rt,
                    D2d1SizeU {
                        width: 2,
                        height: 2,
                    },
                    white_px.as_ptr().cast(),
                    8,
                    ptr::null(),
                    &mut bmp,
                )
            },
            S_OK
        );
        unsafe {
            clear(rt, &black);
            set_xform(
                rt,
                &D2d1Matrix3x2F {
                    m11: 2.0,
                    m22: 2.0,
                    dx: 10.0,
                    dy: 10.0,
                    ..D2d1Matrix3x2F::identity()
                },
            );
            // World [5..15, 5..15] -> Device [20..40, 20..40]
            draw_bmp(
                rt,
                bmp,
                &D2d1RectF {
                    left: 5.0,
                    top: 5.0,
                    right: 15.0,
                    bottom: 15.0,
                },
                0.5,
                D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                ptr::null(),
            );
            set_xform(rt, &D2d1Matrix3x2F::identity());
        }
        let (_, _, _, px_bmp) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let inside = pixel_at(&px_bmp, w, 30, 30);
        assert!(
            (inside[0] as i32 - 128).abs() <= 2 && inside[3] == 255,
            "50% opacity white over black should be ~128, got {inside:?}"
        );
        assert_eq!(pixel_at(&px_bmp, w, 15, 15), [0, 0, 0, 255]);

        unsafe {
            release(bmp);
            release(red);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn draw_text_layout_underline_and_strikethrough_pixels() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let (w, h) = (260u32, 90u32);
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_hwnd(
                    fac,
                    &D2d1RenderTargetProperties::default(),
                    &D2d1HwndRenderTargetProperties {
                        hwnd: ptr::null_mut(),
                        pixel_size: D2d1SizeU {
                            width: w,
                            height: h,
                        },
                        present_options: 0,
                    },
                    &mut rt,
                )
            },
            S_OK
        );
        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let mut brush: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_solid(
                    rt,
                    &D2d1ColorF {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 1.0,
                    },
                    ptr::null(),
                    &mut brush,
                )
            },
            S_OK
        );

        let mut dw_fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::dwrite_com::hle_dwrite_create_factory(
                    crate::dwrite_com::DWRITE_FACTORY_TYPE_SHARED,
                    &crate::dwrite_com::IID_IDWRITE_FACTORY,
                    &mut dw_fac,
                )
            },
            S_OK
        );
        let create_tf: abi!(
            fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(dw_fac, 15) };
        let create_tl: abi!(
            fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(dw_fac, 18) };
        let fam_w: Vec<u16> = "AnotherLayer Sans\0".encode_utf16().collect();
        let loc_w: Vec<u16> = "en-us\0".encode_utf16().collect();
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    dw_fac,
                    fam_w.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    28.0,
                    loc_w.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let txt: Vec<u16> = "AAA BBB".encode_utf16().collect();
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    dw_fac,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    240.0,
                    80.0,
                    &mut tl,
                )
            },
            S_OK
        );
        let set_ul: abi!(fn(*mut c_void, i32, crate::dwrite_com::DwriteTextRange) -> i32) =
            unsafe { vslot(tl, 36) };
        let set_st: abi!(fn(*mut c_void, i32, crate::dwrite_com::DwriteTextRange) -> i32) =
            unsafe { vslot(tl, 37) };
        assert_eq!(
            unsafe {
                set_ul(
                    tl,
                    1,
                    crate::dwrite_com::DwriteTextRange {
                        start_position: 0,
                        length: 3,
                    },
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                set_st(
                    tl,
                    1,
                    crate::dwrite_com::DwriteTextRange {
                        start_position: 4,
                        length: 3,
                    },
                )
            },
            S_OK
        );

        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let draw_tl: abi!(fn(*mut c_void, D2d1Point2F, *mut c_void, *mut c_void, u32)) =
            unsafe { vslot(rt, 28) };
        let bg = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        unsafe {
            clear(rt, &bg);
            draw_tl(rt, D2d1Point2F { x: 10.0, y: 12.0 }, tl, brush, 0);
        }
        let (_, _, _, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let layout =
            unsafe { crate::dwrite_com::extract_text_layout_runs(tl, 10.0, 12.0) }.unwrap();
        assert_eq!(layout.decorations.len(), 2);
        let ul_dec = layout
            .decorations
            .iter()
            .min_by(|a, b| a.x.total_cmp(&b.x))
            .copied()
            .unwrap();
        let st_dec = layout
            .decorations
            .iter()
            .max_by(|a, b| a.x.total_cmp(&b.x))
            .copied()
            .unwrap();
        let ul_x = (ul_dec.x + ul_dec.width * 0.5) as u32;
        let ul_y = (ul_dec.y + ul_dec.thickness * 0.5) as u32;
        let st_x = (st_dec.x + st_dec.width * 0.5) as u32;
        let st_y = (st_dec.y + st_dec.thickness * 0.5) as u32;
        assert_eq!(pixel_at(&px, w, ul_x, ul_y), [255, 255, 255, 255]);
        assert_eq!(pixel_at(&px, w, st_x, st_y), [255, 255, 255, 255]);
        // No underline below the strikethrough-only span.
        assert_eq!(pixel_at(&px, w, st_x, ul_y), [0, 0, 0, 255]);

        unsafe {
            release(tl);
            release(tf);
            release(dw_fac);
            release(brush);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn d2d1_fuzz_hardening_nan_clips_arcs_edges_and_deep_geometry() {
        // 1. Degenerate / NaN / Inf arc segments must produce zero non-finite points.
        let mut arc_pts = Vec::new();
        let bad_arc = D2d1ArcSegment {
            point: D2d1Point2F {
                x: f32::NAN,
                y: 10.0,
            },
            size: D2d1SizeF {
                width: 20.0,
                height: f32::INFINITY,
            },
            rotation_angle: f32::NAN,
            sweep_direction: 0,
            arc_size: 0,
        };
        flatten_arc(D2d1Point2F { x: 0.0, y: 0.0 }, &bad_arc, &mut arc_pts);
        assert!(arc_pts.is_empty());

        // 2. Scan-edge construction drops NaN/Inf and degenerate zero-height segments.
        let figs = vec![PathFigure {
            points: vec![
                D2d1Point2F {
                    x: f32::NAN,
                    y: 0.0,
                },
                D2d1Point2F {
                    x: f32::INFINITY,
                    y: 5.0,
                },
                D2d1Point2F { x: 1.0, y: 2.0 },
                D2d1Point2F { x: 1.0, y: 2.0 },
            ],
            closed: true,
            filled: true,
        }];
        assert!(build_scan_edges(&figs).is_empty());

        // 3. Deeply nested Transformed geometry stops cleanly at D2D1_MAX_GEOMETRY_DEPTH.
        let factory = Arc::new(D2d1FactoryState {
            factory_type: D2D1_FACTORY_TYPE_SINGLE_THREADED,
        });
        let mut cur = Arc::new(GeometryData {
            factory: Arc::clone(&factory),
            depth: 0,
            kind: GeometryKind::Rectangle(D2d1RectF {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            }),
        });
        for i in 0..80 {
            cur = Arc::new(GeometryData {
                factory: Arc::clone(&factory),
                depth: i + 1,
                kind: GeometryKind::Transformed {
                    source: cur,
                    transform: D2d1Matrix3x2F::identity(),
                },
            });
        }
        let (_, flattened) = flatten_geometry(&cur, &D2d1Matrix3x2F::identity());
        assert!(flattened.is_empty());

        // 4. NaN / huge clip bounds clamp safely without panicking.
        let surf = PixelSurface::new(
            16,
            16,
            D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            96.0,
            96.0,
        )
        .expect("surface");
        let rt_state = RenderTargetState {
            kind: RenderTargetKind::Wic,
            hwnd: ptr::null_mut(),
            wic_bitmap: ptr::null_mut(),
            dxgi_target: None,
            surface: Arc::new(Mutex::new(surf)),
            transform: D2d1Matrix3x2F::identity(),
            antialias_mode: 0,
            text_antialias_mode: 0,
            text_rendering_params: ptr::null_mut(),
            tag1: 0,
            tag2: 0,
            clip_stack: Vec::new(),
            clip_overflow_depth: 0,
            layer_stack: Vec::new(),
            layer_overflow_depth: 0,
            in_draw: false,
        };
        let nan_clip = rt_state.transformed_clip_bounds(&D2d1RectF {
            left: f32::NAN,
            top: 0.0,
            right: 10.0,
            bottom: 10.0,
        });
        assert_eq!(nan_clip.0, nan_clip.2);
        let huge_clip = rt_state.transformed_clip_bounds(&D2d1RectF {
            left: -1e30,
            top: -1e30,
            right: 1e30,
            bottom: 1e30,
        });
        assert_eq!(huge_clip, (0, 0, 16, 16));
    }

    #[test]
    fn bitmap_brush_extend_modes_opacity_transform_and_shapes() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let rt_props = D2d1RenderTargetProperties {
            rt_type: 0,
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
            usage: 0,
            min_level: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: 0x2610usize as *mut c_void,
            pixel_size: D2d1SizeU {
                width: 16,
                height: 8,
            },
            present_options: 0,
        };
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        assert_eq!(
            unsafe { create_hwnd(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        // Build a 2x1 BGRA bitmap: x=0 Red [0,0,255,255], x=1 Blue [255,0,0,255].
        let bmp_px: [u8; 8] = [0, 0, 255, 255, 255, 0, 0, 255];
        let bmp_props = D2d1BitmapProperties::default();
        let create_bmp: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    rt,
                    D2d1SizeU {
                        width: 2,
                        height: 1,
                    },
                    bmp_px.as_ptr().cast(),
                    8,
                    &bmp_props,
                    &mut bmp,
                )
            },
            S_OK
        );

        let create_bb: abi!(
            fn(
                *mut c_void,
                *mut c_void,
                *const D2d1BitmapBrushProperties,
                *const D2d1BrushProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 7) };
        let bbp = D2d1BitmapBrushProperties {
            extend_mode_x: D2D1_EXTEND_MODE_WRAP,
            extend_mode_y: D2D1_EXTEND_MODE_CLAMP,
            interpolation_mode: D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
        };
        let bp = D2d1BrushProperties::default();
        let mut bb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_bb(rt, bmp, &bbp, &bp, &mut bb) }, S_OK);

        // Verify QI and getters/setters.
        let qi: abi!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { vslot(bb, 0) };
        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(bb, &IID_ID2D1_BITMAP_BRUSH, &mut qi_out) },
            S_OK
        );
        assert_eq!(qi_out, bb);
        unsafe { release(qi_out) };

        let get_ex: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(bb, 12) };
        let get_ey: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(bb, 13) };
        let get_interp: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(bb, 14) };
        let get_bmp: abi!(fn(*mut c_void, *mut *mut c_void)) = unsafe { vslot(bb, 15) };
        let set_ex: abi!(fn(*mut c_void, u32)) = unsafe { vslot(bb, 8) };
        let set_op: abi!(fn(*mut c_void, f32)) = unsafe { vslot(bb, 4) };
        let set_tx: abi!(fn(*mut c_void, *const D2d1Matrix3x2F)) = unsafe { vslot(bb, 5) };
        let set_bmp: abi!(fn(*mut c_void, *mut c_void)) = unsafe { vslot(bb, 11) };

        assert_eq!(unsafe { get_ex(bb) }, D2D1_EXTEND_MODE_WRAP);
        assert_eq!(unsafe { get_ey(bb) }, D2D1_EXTEND_MODE_CLAMP);
        assert_eq!(
            unsafe { get_interp(bb) },
            D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR
        );
        let mut got_bmp: *mut c_void = ptr::null_mut();
        unsafe { get_bmp(bb, &mut got_bmp) };
        assert_eq!(got_bmp, bmp);
        unsafe { release(got_bmp) };

        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let fill_rrect: abi!(fn(*mut c_void, *const D2d1RoundedRect, *mut c_void)) =
            unsafe { vslot(rt, 19) };
        let fill_ellipse: abi!(fn(*mut c_void, *const D2d1Ellipse, *mut c_void)) =
            unsafe { vslot(rt, 21) };
        let fill_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void)) =
            unsafe { vslot(rt, 23) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };

        let rect_full = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 6.0,
            bottom: 1.0,
        };
        let transparent = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };

        // WRAP mode: R, B, R, B, R, B.
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            fill_rect(rt, &rect_full, bb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, wrap_px) = unsafe { read_render_target_pixels(rt) }.expect("wrap px");
        assert_eq!(pixel_at(&wrap_px, 16, 0, 0), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&wrap_px, 16, 1, 0), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&wrap_px, 16, 2, 0), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&wrap_px, 16, 3, 0), [255, 0, 0, 255]);

        // MIRROR mode: R, B, B, R, R, B.
        unsafe {
            set_ex(bb, D2D1_EXTEND_MODE_MIRROR);
            begin_draw(rt);
            clear(rt, &transparent);
            fill_rect(rt, &rect_full, bb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, mirror_px) = unsafe { read_render_target_pixels(rt) }.expect("mirror px");
        assert_eq!(pixel_at(&mirror_px, 16, 0, 0), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&mirror_px, 16, 1, 0), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&mirror_px, 16, 2, 0), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&mirror_px, 16, 3, 0), [0, 0, 255, 255]);

        // CLAMP mode: R, B, B, B, B, B.
        unsafe {
            set_ex(bb, D2D1_EXTEND_MODE_CLAMP);
            begin_draw(rt);
            clear(rt, &transparent);
            fill_rect(rt, &rect_full, bb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, clamp_px) = unsafe { read_render_target_pixels(rt) }.expect("clamp px");
        assert_eq!(pixel_at(&clamp_px, 16, 0, 0), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&clamp_px, 16, 3, 0), [255, 0, 0, 255]);

        // Transform (+1 in X) + Opacity (0.5) on FillRoundedRectangle, FillEllipse, and scanline FillGeometry.
        let shift = D2d1Matrix3x2F {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 1.0,
            dy: 0.0,
        };
        let create_rect_geo: abi!(fn(*mut c_void, *const D2d1RectF, *mut *mut c_void) -> i32) =
            unsafe { vslot(fac, 5) };
        let mut rgeo: *mut c_void = ptr::null_mut();
        let geo_rect = D2d1RectF {
            left: 0.0,
            top: 4.0,
            right: 4.0,
            bottom: 6.0,
        };
        assert_eq!(unsafe { create_rect_geo(fac, &geo_rect, &mut rgeo) }, S_OK);
        unsafe {
            set_ex(bb, D2D1_EXTEND_MODE_WRAP);
            set_tx(bb, &shift);
            set_op(bb, 0.5);
            begin_draw(rt);
            clear(rt, &transparent);
            let rr = D2d1RoundedRect {
                rect: D2d1RectF {
                    left: 0.0,
                    top: 0.0,
                    right: 4.0,
                    bottom: 4.0,
                },
                radius_x: 0.0,
                radius_y: 0.0,
            };
            fill_rrect(rt, &rr, bb);
            let ell = D2d1Ellipse {
                point: D2d1Point2F { x: 10.0, y: 4.0 },
                radius_x: 3.0,
                radius_y: 3.0,
            };
            fill_ellipse(rt, &ell, bb);
            fill_geo(rt, rgeo, bb, ptr::null_mut());
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, shape_px) = unsafe { read_render_target_pixels(rt) }.expect("shape px");
        // Shifted by +1 so world x=0 samples u=-1 which wraps to x=1 (Blue) at 50% opacity.
        let p_geo = pixel_at(&shape_px, 16, 0, 5);
        assert!(
            p_geo[0] >= 125 && p_geo[0] <= 130,
            "expected half blue, got {p_geo:?}"
        );
        assert!(
            p_geo[3] >= 125 && p_geo[3] <= 130,
            "expected half alpha, got {p_geo:?}"
        );
        assert!(pixel_at(&shape_px, 16, 10, 4)[3] >= 125);
        assert!(pixel_at(&shape_px, 16, 1, 1)[3] >= 125);

        // SetBitmap(NULL) clears bitmap safely without crashing on draw.
        unsafe {
            set_bmp(bb, ptr::null_mut());
            begin_draw(rt);
            fill_rect(rt, &rect_full, bb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
            release(rgeo);
            release(bb);
            release(bmp);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn stroke_style_dashes_caps_and_bilinear_draw_bitmap() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let rt_props = D2d1RenderTargetProperties {
            rt_type: 0,
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
            usage: 0,
            min_level: 0,
        };
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: 0x2611usize as *mut c_void,
            pixel_size: D2d1SizeU {
                width: 48,
                height: 24,
            },
            present_options: 0,
        };
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let white = D2d1ColorF {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        let mut brush: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_solid(rt, &white, ptr::null(), &mut brush) },
            S_OK
        );

        let create_ss: abi!(
            fn(
                *mut c_void,
                *const D2d1StrokeStyleProperties,
                *const f32,
                u32,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 11) };
        let dash_props = D2d1StrokeStyleProperties {
            start_cap: D2D1_CAP_STYLE_FLAT,
            end_cap: D2D1_CAP_STYLE_FLAT,
            dash_cap: D2D1_CAP_STYLE_FLAT,
            line_join: D2D1_LINE_JOIN_MITER,
            miter_limit: 10.0,
            dash_style: D2D1_DASH_STYLE_DASH,
            dash_offset: 0.0,
        };
        let mut ss_dash: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_ss(fac, &dash_props, ptr::null(), 0, &mut ss_dash) },
            S_OK
        );
        let custom_props = D2d1StrokeStyleProperties {
            dash_style: D2D1_DASH_STYLE_CUSTOM,
            dash_offset: 2.0,
            ..dash_props
        };
        let custom_dashes = [3.0f32, 2.0f32, 1.0f32]; // odd length -> repeats!
        let mut ss_custom: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_ss(
                    fac,
                    &custom_props,
                    custom_dashes.as_ptr(),
                    custom_dashes.len() as u32,
                    &mut ss_custom,
                )
            },
            S_OK
        );
        let dot_props = D2d1StrokeStyleProperties {
            start_cap: D2D1_CAP_STYLE_ROUND,
            end_cap: D2D1_CAP_STYLE_ROUND,
            dash_cap: D2D1_CAP_STYLE_ROUND,
            line_join: D2D1_LINE_JOIN_ROUND,
            miter_limit: 10.0,
            dash_style: D2D1_DASH_STYLE_DOT,
            dash_offset: 0.0,
        };
        let mut ss_dot: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_ss(fac, &dot_props, ptr::null(), 0, &mut ss_dot) },
            S_OK
        );

        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let draw_line: abi!(
            fn(*mut c_void, D2d1Point2F, D2d1Point2F, *mut c_void, f32, *mut c_void)
        ) = unsafe { vslot(rt, 15) };
        let draw_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void, f32, *mut c_void)) =
            unsafe { vslot(rt, 16) };
        let draw_rrect: abi!(
            fn(*mut c_void, *const D2d1RoundedRect, *mut c_void, f32, *mut c_void)
        ) = unsafe { vslot(rt, 18) };
        let draw_ellipse: abi!(fn(*mut c_void, *const D2d1Ellipse, *mut c_void, f32, *mut c_void)) =
            unsafe { vslot(rt, 20) };
        let draw_bitmap: abi!(
            fn(*mut c_void, *mut c_void, *const D2d1RectF, f32, u32, *const D2d1RectF)
        ) = unsafe { vslot(rt, 26) };
        let set_tx: abi!(fn(*mut c_void, *const D2d1Matrix3x2F)) = unsafe { vslot(rt, 30) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };

        // 1. Dashed line (stroke_width=2 -> pattern [4px dash, 4px gap, ...]) and dashed rect/rrect/ellipse.
        let transparent = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            draw_line(
                rt,
                D2d1Point2F { x: 0.0, y: 4.5 },
                D2d1Point2F { x: 24.0, y: 4.5 },
                brush,
                2.0,
                ss_dash,
            );
            let box_r = D2d1RectF {
                left: 2.0,
                top: 10.0,
                right: 30.0,
                bottom: 20.0,
            };
            draw_rect(rt, &box_r, brush, 2.0, ss_custom);
            let rr = D2d1RoundedRect {
                rect: D2d1RectF {
                    left: 34.0,
                    top: 2.0,
                    right: 46.0,
                    bottom: 10.0,
                },
                radius_x: 2.0,
                radius_y: 2.0,
            };
            draw_rrect(rt, &rr, brush, 2.0, ss_dot);
            let ell = D2d1Ellipse {
                point: D2d1Point2F { x: 40.0, y: 17.0 },
                radius_x: 5.0,
                radius_y: 4.0,
            };
            draw_ellipse(rt, &ell, brush, 2.0, ss_dash);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, dash_px) = unsafe { read_render_target_pixels(rt) }.expect("dash px");
        let a_at = |x: u32, y: u32| pixel_at(&dash_px, 48, x, y)[3];
        // Dash covers x=0..4, gap covers x=4..8, dash covers x=8..12.
        assert!(a_at(1, 4) > 200, "expected dash pixel at x=1");
        assert_eq!(a_at(6, 4), 0, "expected gap pixel at x=6");
        assert!(a_at(10, 4) > 200, "expected dash pixel at x=10");
        // Verify dashed rectangle border has both lit pixels and gaps along its top edge.
        let mut lit = 0usize;
        let mut gaps = 0usize;
        for x in 3..29 {
            if a_at(x, 10) > 128 {
                lit += 1;
            } else if a_at(x, 10) == 0 {
                gaps += 1;
            }
        }
        assert!(
            lit > 0 && gaps > 0,
            "expected dashed rect border (lit={lit}, gaps={gaps})"
        );
        // Verify dotted rounded rect emitted at least one visible dot pixel.
        let dot_lit = (34..46).any(|x| a_at(x, 2) > 100);
        assert!(
            dot_lit,
            "expected dotted rounded rect pixels with ROUND cap"
        );

        // Verify StrokeContainsPoint honors dash gaps on a rectangle geometry.
        let create_rect_geo: abi!(fn(*mut c_void, *const D2d1RectF, *mut *mut c_void) -> i32) =
            unsafe { vslot(fac, 5) };
        let geo_r = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 24.0,
            bottom: 10.0,
        };
        let mut rgeo: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_rect_geo(fac, &geo_r, &mut rgeo) }, S_OK);
        let stroke_contains: abi!(
            fn(
                *mut c_void,
                D2d1Point2F,
                f32,
                *mut c_void,
                *const D2d1Matrix3x2F,
                f32,
                *mut i32,
            ) -> i32
        ) = unsafe { vslot(rgeo, 6) };
        let mut hit_dash = 0i32;
        let mut hit_gap = 1i32;
        assert_eq!(
            unsafe {
                stroke_contains(
                    rgeo,
                    D2d1Point2F { x: 1.0, y: 0.0 },
                    2.0,
                    ss_dash,
                    ptr::null(),
                    0.25,
                    &mut hit_dash,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                stroke_contains(
                    rgeo,
                    D2d1Point2F { x: 6.0, y: 0.0 },
                    2.0,
                    ss_dash,
                    ptr::null(),
                    0.25,
                    &mut hit_gap,
                )
            },
            S_OK
        );
        assert_eq!(hit_dash, 1);
        assert_eq!(hit_gap, 0);

        // 2. Verify bilinear DrawBitmap produces smooth intermediate values between black and white.
        let bw_px: [u8; 8] = [0, 0, 0, 255, 255, 255, 255, 255];
        let create_bmp: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let bmp_props = D2d1BitmapProperties::default();
        let mut bw_bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    rt,
                    D2d1SizeU {
                        width: 2,
                        height: 1,
                    },
                    bw_px.as_ptr().cast(),
                    8,
                    &bmp_props,
                    &mut bw_bmp,
                )
            },
            S_OK
        );
        let dst_r = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 8.0,
            bottom: 2.0,
        };
        let src_r = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 2.0,
            bottom: 1.0,
        };
        let tx = D2d1Matrix3x2F {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 4.0,
            dy: 2.0,
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            set_tx(rt, &tx);
            draw_bitmap(
                rt,
                bw_bmp,
                &dst_r,
                1.0,
                D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                &src_r,
            );
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, lin_px) = unsafe { read_render_target_pixels(rt) }.expect("linear px");
        let mid_r = pixel_at(&lin_px, 48, 7, 2)[2];
        let mid_r2 = pixel_at(&lin_px, 48, 8, 2)[2];
        assert!(
            mid_r > 30 && mid_r < 225 && mid_r2 > mid_r,
            "expected smooth bilinear gradient across translated dst, got {mid_r} -> {mid_r2}"
        );
        // NaN rect safety check.
        let nan_r = D2d1RectF {
            left: f32::NAN,
            top: 0.0,
            right: 2.0,
            bottom: 1.0,
        };
        unsafe {
            begin_draw(rt);
            draw_bitmap(
                rt,
                bw_bmp,
                &dst_r,
                1.0,
                D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                &nan_r,
            );
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
            release(bw_bmp);
            release(rgeo);
            release(ss_dot);
            release(ss_custom);
            release(ss_dash);
            release(brush);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn d2d1_layer_parameters_abi_and_create_layer_lifecycle() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        assert_eq!(std::mem::size_of::<D2d1LayerParameters>(), 72);
        assert_eq!(std::mem::offset_of!(D2d1LayerParameters, content_bounds), 0);
        assert_eq!(
            std::mem::offset_of!(D2d1LayerParameters, geometric_mask),
            16
        );
        assert_eq!(
            std::mem::offset_of!(D2d1LayerParameters, mask_antialias_mode),
            24
        );
        assert_eq!(
            std::mem::offset_of!(D2d1LayerParameters, mask_transform),
            28
        );
        assert_eq!(std::mem::offset_of!(D2d1LayerParameters, opacity), 52);
        assert_eq!(std::mem::offset_of!(D2d1LayerParameters, opacity_brush), 56);
        assert_eq!(std::mem::offset_of!(D2d1LayerParameters, layer_options), 64);

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY, ptr::null(), &mut fac) },
            S_OK
        );
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 64,
                height: 64,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_layer: abi!(fn(*mut c_void, *const D2d1SizeF, *mut *mut c_void) -> i32) =
            unsafe { vslot(rt, 13) };
        let mut layer_default: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_layer(rt, ptr::null(), &mut layer_default) },
            S_OK
        );
        let layer_get_size: abi!(fn(*mut c_void, *mut D2d1SizeF) -> *mut D2d1SizeF) =
            unsafe { vslot(layer_default, 4) };
        let mut sz = D2d1SizeF {
            width: 99.0,
            height: 99.0,
        };
        unsafe { layer_get_size(layer_default, &mut sz) };
        assert_eq!(sz, D2d1SizeF::default());

        let want = D2d1SizeF {
            width: 48.0,
            height: 24.0,
        };
        let mut layer_sized: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_layer(rt, &want, &mut layer_sized) }, S_OK);
        unsafe { layer_get_size(layer_sized, &mut sz) };
        assert_eq!(sz, want);

        // QueryInterface for IID_ID2D1_LAYER succeeds and preserves refcount.
        let qi: abi!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { vslot(layer_sized, 0) };
        let release: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(layer_sized, 2) };
        let mut queried: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(layer_sized, &IID_ID2D1_LAYER, &mut queried) },
            S_OK
        );
        assert_eq!(queried, layer_sized);
        assert_eq!(unsafe { release(queried) }, 1);

        // Invalid NaN/negative layer sizes are rejected cleanly.
        let bad_size = D2d1SizeF {
            width: -1.0,
            height: 10.0,
        };
        let mut bad_layer: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_layer(rt, &bad_size, &mut bad_layer) },
            E_INVALIDARG
        );
        let nan_size = D2d1SizeF {
            width: f32::NAN,
            height: 10.0,
        };
        assert_eq!(
            unsafe { create_layer(rt, &nan_size, &mut bad_layer) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { create_layer(rt, ptr::null(), ptr::null_mut()) },
            E_POINTER
        );

        unsafe {
            assert_eq!(release(layer_sized), 0);
            assert_eq!(release(layer_default), 0);
            assert_eq!(release(rt), 0);
            assert_eq!(release(fac), 0);
        }
    }

    #[test]
    fn nested_push_pop_layer_opacity_geometric_mask_and_opacity_brush() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY, ptr::null(), &mut fac) },
            S_OK
        );
        let create_rect_geo: abi!(fn(*mut c_void, *const D2d1RectF, *mut *mut c_void) -> i32) =
            unsafe { vslot(fac, 5) };
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };

        let rt_props = D2d1RenderTargetProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            ..Default::default()
        };
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 64,
                height: 64,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_bitmap: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let create_bmp_brush: abi!(
            fn(
                *mut c_void,
                *mut c_void,
                *const D2d1BitmapBrushProperties,
                *const D2d1BrushProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 7) };
        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let create_stops: abi!(
            fn(*mut c_void, *const D2d1GradientStop, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 9) };
        let create_linear: abi!(
            fn(
                *mut c_void,
                *const D2d1LinearGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 10) };
        let create_radial: abi!(
            fn(
                *mut c_void,
                *const D2d1RadialGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 11) };
        let create_layer: abi!(fn(*mut c_void, *const D2d1SizeF, *mut *mut c_void) -> i32) =
            unsafe { vslot(rt, 13) };
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let push_layer: abi!(fn(*mut c_void, *const c_void, *mut c_void)) =
            unsafe { vslot(rt, 40) };
        let pop_layer: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 41) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };
        let release: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(rt, 2) };

        let transparent = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };
        let red = D2d1ColorF {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let blue = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 1.0,
            a: 1.0,
        };
        let green_half = D2d1ColorF {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 0.5,
        };
        let mut red_brush: *mut c_void = ptr::null_mut();
        let mut blue_brush: *mut c_void = ptr::null_mut();
        let mut solid_opacity_brush: *mut c_void = ptr::null_mut();
        let mut layer1: *mut c_void = ptr::null_mut();
        let mut layer2: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(create_solid(rt, &red, ptr::null(), &mut red_brush), S_OK);
            assert_eq!(create_solid(rt, &blue, ptr::null(), &mut blue_brush), S_OK);
            assert_eq!(
                create_solid(rt, &green_half, ptr::null(), &mut solid_opacity_brush),
                S_OK
            );
            assert_eq!(create_layer(rt, ptr::null(), &mut layer1), S_OK);
            assert_eq!(create_layer(rt, ptr::null(), &mut layer2), S_OK);
        }

        // 1. Nested PushLayer/PopLayer with opacity and contentBounds clipping.
        let full = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 64.0,
            bottom: 64.0,
        };
        let inner_bounds = D2d1RectF {
            left: 8.0,
            top: 8.0,
            right: 32.0,
            bottom: 32.0,
        };
        let outer_params = D2d1LayerParameters {
            opacity: 0.5,
            ..Default::default()
        };
        let inner_params = D2d1LayerParameters {
            content_bounds: inner_bounds,
            opacity: 0.5,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&outer_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            push_layer(
                rt,
                (&inner_params as *const D2d1LayerParameters).cast(),
                layer2,
            );
            fill_rect(rt, &full, red_brush);
            pop_layer(rt);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_nested) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let inside = pixel_at(&px_nested, 64, 16, 16);
        let outside = pixel_at(&px_nested, 64, 4, 4);
        assert!(
            (inside[3] as i32 - 64).abs() <= 2 && (inside[2] as i32 - 64).abs() <= 2,
            "nested 0.5*0.5 opacity should yield ~64 premul red/alpha, got {inside:?}"
        );
        assert_eq!(
            outside,
            [0, 0, 0, 0],
            "contentBounds should clip outer area"
        );

        // 2. Geometric mask + maskTransform (shifted 10x10 rect moved to [20..30, 12..22]).
        let base_mask_rect = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 10.0,
            bottom: 10.0,
        };
        let mut mask_geo: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_rect_geo(fac, &base_mask_rect, &mut mask_geo) },
            S_OK
        );
        let geo_params = D2d1LayerParameters {
            geometric_mask: mask_geo,
            mask_antialias_mode: D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
            mask_transform: D2d1Matrix3x2F {
                m11: 1.0,
                m12: 0.0,
                m21: 0.0,
                m22: 1.0,
                dx: 20.0,
                dy: 12.0,
            },
            opacity: 1.0,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&geo_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            fill_rect(rt, &full, blue_brush);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_geo) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_geo, 64, 25, 17), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&px_geo, 64, 5, 5), [0, 0, 0, 0]);
        assert_eq!(pixel_at(&px_geo, 64, 35, 17), [0, 0, 0, 0]);

        // 3. Opacity brush: solid, linear gradient, radial gradient, and bitmap brush!
        let stops = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 0.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let mut gsc: *mut c_void = ptr::null_mut();
        let mut lin_op: *mut c_void = ptr::null_mut();
        let mut rad_op: *mut c_void = ptr::null_mut();
        let lgp = D2d1LinearGradientBrushProperties {
            start_point: D2d1Point2F { x: 0.0, y: 0.0 },
            end_point: D2d1Point2F { x: 64.0, y: 0.0 },
        };
        let rgp = D2d1RadialGradientBrushProperties {
            center: D2d1Point2F { x: 32.0, y: 32.0 },
            gradient_origin_offset: D2d1Point2F { x: 0.0, y: 0.0 },
            radius_x: 32.0,
            radius_y: 32.0,
        };
        let mut bmp_mask: *mut c_void = ptr::null_mut();
        let mut bmp_op: *mut c_void = ptr::null_mut();
        // 2x1 bitmap: left pixel alpha=0, right pixel alpha=255.
        let mask_pixels: [u8; 8] = [0, 0, 0, 0, 255, 255, 255, 255];
        let bmp_props = D2d1BitmapProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
        };
        unsafe {
            assert_eq!(create_stops(rt, stops.as_ptr(), 2, 0, 0, &mut gsc), S_OK);
            assert_eq!(create_linear(rt, &lgp, ptr::null(), gsc, &mut lin_op), S_OK);
            assert_eq!(create_radial(rt, &rgp, ptr::null(), gsc, &mut rad_op), S_OK);
            assert_eq!(
                create_bitmap(
                    rt,
                    D2d1SizeU {
                        width: 2,
                        height: 1
                    },
                    mask_pixels.as_ptr().cast(),
                    8,
                    &bmp_props,
                    &mut bmp_mask
                ),
                S_OK
            );
            let bb_props = D2d1BitmapBrushProperties {
                extend_mode_x: D2D1_EXTEND_MODE_WRAP,
                extend_mode_y: D2D1_EXTEND_MODE_WRAP,
                interpolation_mode: D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
            };
            assert_eq!(
                create_bmp_brush(rt, bmp_mask, &bb_props, ptr::null(), &mut bmp_op),
                S_OK
            );
        }

        // Solid opacity brush (alpha=0.5).
        let solid_params = D2d1LayerParameters {
            opacity: 1.0,
            opacity_brush: solid_opacity_brush,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&solid_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            fill_rect(rt, &full, red_brush);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_solid) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let sp = pixel_at(&px_solid, 64, 10, 10);
        assert!(
            (sp[3] as i32 - 128).abs() <= 2,
            "solid opacity brush 0.5 should yield ~128 alpha, got {sp:?}"
        );

        // Linear gradient opacity brush (left transparent, right opaque).
        let lin_params = D2d1LayerParameters {
            opacity: 1.0,
            opacity_brush: lin_op,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&lin_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            fill_rect(rt, &full, red_brush);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_lin) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert!(pixel_at(&px_lin, 64, 2, 10)[3] < 20);
        assert!(pixel_at(&px_lin, 64, 32, 10)[3] > 100 && pixel_at(&px_lin, 64, 32, 10)[3] < 160);
        assert!(pixel_at(&px_lin, 64, 62, 10)[3] > 235);

        // Radial gradient opacity brush (center transparent, edge opaque).
        let rad_params = D2d1LayerParameters {
            opacity: 1.0,
            opacity_brush: rad_op,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&rad_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            fill_rect(rt, &full, red_brush);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_rad) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert!(pixel_at(&px_rad, 64, 32, 32)[3] < 15);
        assert!(pixel_at(&px_rad, 64, 2, 32)[3] > 220);

        // Bitmap opacity brush (alternating transparent/opaque columns).
        let bmp_params = D2d1LayerParameters {
            opacity: 1.0,
            opacity_brush: bmp_op,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            push_layer(
                rt,
                (&bmp_params as *const D2d1LayerParameters).cast(),
                layer1,
            );
            fill_rect(rt, &full, red_brush);
            pop_layer(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_bmp) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_bmp, 64, 0, 5)[3], 0);
        assert_eq!(pixel_at(&px_bmp, 64, 1, 5)[3], 255);
        assert_eq!(pixel_at(&px_bmp, 64, 2, 5)[3], 0);
        assert_eq!(pixel_at(&px_bmp, 64, 3, 5)[3], 255);

        // 4. Depth cap (>32), NaN/oversized bounds, and unbalanced PopLayer fuzz safety.
        let nan_params = D2d1LayerParameters {
            content_bounds: D2d1RectF {
                left: f32::NAN,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            },
            opacity: f32::NAN,
            ..Default::default()
        };
        let huge_params = D2d1LayerParameters {
            content_bounds: D2d1RectF {
                left: -1e38,
                top: -1e38,
                right: 1e38,
                bottom: 1e38,
            },
            opacity: 1.0,
            ..Default::default()
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            for _ in 0..40 {
                push_layer(
                    rt,
                    (&huge_params as *const D2d1LayerParameters).cast(),
                    ptr::null_mut(),
                );
            }
            push_layer(
                rt,
                (&nan_params as *const D2d1LayerParameters).cast(),
                ptr::null_mut(),
            );
            fill_rect(rt, &full, red_brush);
            for _ in 0..50 {
                pop_layer(rt);
            }
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
            release(bmp_op);
            release(bmp_mask);
            release(rad_op);
            release(lin_op);
            release(gsc);
            release(mask_geo);
            release(layer2);
            release(layer1);
            release(solid_opacity_brush);
            release(blue_brush);
            release(red_brush);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn fill_opacity_mask_with_gradient_and_bitmap_brush() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY, ptr::null(), &mut fac) },
            S_OK
        );
        let create_hwnd_rt: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let rt_props = D2d1RenderTargetProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            ..Default::default()
        };
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 64,
                height: 32,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_hwnd_rt(fac, &rt_props, &hwnd_props, &mut rt) },
            S_OK
        );

        let create_bitmap: abi!(
            fn(
                *mut c_void,
                D2d1SizeU,
                *const c_void,
                u32,
                *const D2d1BitmapProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 4) };
        let create_bmp_brush: abi!(
            fn(
                *mut c_void,
                *mut c_void,
                *const D2d1BitmapBrushProperties,
                *const D2d1BrushProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 7) };
        let create_stops: abi!(
            fn(*mut c_void, *const D2d1GradientStop, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 9) };
        let create_linear: abi!(
            fn(
                *mut c_void,
                *const D2d1LinearGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 10) };
        let fill_opacity_mask: abi!(
            fn(*mut c_void, *mut c_void, *mut c_void, u32, *const D2d1RectF, *const D2d1RectF)
        ) = unsafe { vslot(rt, 25) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };
        let release: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(rt, 2) };

        let bmp_props = D2d1BitmapProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
        };
        // 4x1 alpha mask: 0, 128, 255, 0.
        let mask_px: [u8; 16] = [
            0, 0, 0, 0, // x=0: alpha 0
            0, 0, 0, 128, // x=1: alpha ~0.5
            0, 0, 0, 255, // x=2: alpha 1.0
            0, 0, 0, 0, // x=3: alpha 0
        ];
        // 1x1 solid green bitmap for BitmapBrush.
        let green_px: [u8; 4] = [0, 255, 0, 255];
        let mut mask_bmp: *mut c_void = ptr::null_mut();
        let mut green_bmp: *mut c_void = ptr::null_mut();
        let mut green_brush: *mut c_void = ptr::null_mut();
        let mut gsc: *mut c_void = ptr::null_mut();
        let mut lin_brush: *mut c_void = ptr::null_mut();
        let stops = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let lgp = D2d1LinearGradientBrushProperties {
            start_point: D2d1Point2F { x: 0.0, y: 0.0 },
            end_point: D2d1Point2F { x: 64.0, y: 0.0 },
        };
        unsafe {
            assert_eq!(
                create_bitmap(
                    rt,
                    D2d1SizeU {
                        width: 4,
                        height: 1
                    },
                    mask_px.as_ptr().cast(),
                    16,
                    &bmp_props,
                    &mut mask_bmp
                ),
                S_OK
            );
            assert_eq!(
                create_bitmap(
                    rt,
                    D2d1SizeU {
                        width: 1,
                        height: 1
                    },
                    green_px.as_ptr().cast(),
                    4,
                    &bmp_props,
                    &mut green_bmp
                ),
                S_OK
            );
            assert_eq!(
                create_bmp_brush(rt, green_bmp, ptr::null(), ptr::null(), &mut green_brush),
                S_OK
            );
            assert_eq!(create_stops(rt, stops.as_ptr(), 2, 0, 0, &mut gsc), S_OK);
            assert_eq!(
                create_linear(rt, &lgp, ptr::null(), gsc, &mut lin_brush),
                S_OK
            );
        }

        let transparent = D2d1ColorF::default();
        let dst = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 64.0,
            bottom: 32.0,
        };
        // Linear gradient brush modulated by alpha mask.
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            fill_opacity_mask(
                rt,
                mask_bmp,
                lin_brush,
                D2D1_OPACITY_MASK_CONTENT_GRAPHICS,
                &dst,
                ptr::null(),
            );
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_lin) = unsafe { read_render_target_pixels(rt) }.unwrap();
        assert_eq!(pixel_at(&px_lin, 64, 2, 16)[3], 0);
        let p_mid = pixel_at(&px_lin, 64, 32, 16);
        assert!(
            p_mid[3] > 120 && p_mid[3] < 255,
            "expected modulated alpha at mid, got {p_mid:?}"
        );
        assert_eq!(pixel_at(&px_lin, 64, 62, 16)[3], 0);

        // Bitmap brush modulated by alpha mask + NaN rect safety.
        let nan_rect = D2d1RectF {
            left: f32::NAN,
            top: 0.0,
            right: 10.0,
            bottom: 10.0,
        };
        unsafe {
            begin_draw(rt);
            clear(rt, &transparent);
            fill_opacity_mask(
                rt,
                mask_bmp,
                green_brush,
                D2D1_OPACITY_MASK_CONTENT_TEXT_NATURAL,
                &dst,
                ptr::null(),
            );
            fill_opacity_mask(
                rt,
                mask_bmp,
                green_brush,
                D2D1_OPACITY_MASK_CONTENT_GRAPHICS,
                &nan_rect,
                ptr::null(),
            );
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (_, _, _, px_bmp) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let g_mid = pixel_at(&px_bmp, 64, 40, 16);
        assert!(
            g_mid[1] > 200 && g_mid[0] == 0 && g_mid[2] == 0,
            "expected green bitmap brush output, got {g_mid:?}"
        );

        unsafe {
            release(lin_brush);
            release(gsc);
            release(green_brush);
            release(green_bmp);
            release(mask_bmp);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn hwnd_frame_to_xrgb_and_last_frame_retained_across_destroy() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let hwnd = 0xDEAD_BEEF_1234u64;
        // BGRA pixel (B=0x11, G=0x22, R=0x33, A=0xFF)
        let bgra_frame = D2d1HwndFrame {
            width: 1,
            height: 1,
            is_bgra: true,
            pixels: vec![0x11, 0x22, 0x33, 0xFF],
        };
        assert_eq!(bgra_frame.to_xrgb(), vec![0x0033_2211]);
        publish_hwnd_frame(hwnd, bgra_frame);
        assert!(snapshot_hwnd_frame(hwnd).is_some());
        let last = last_hwnd_frame().expect("last_hwnd_frame must be populated");
        assert_eq!(last.to_xrgb(), vec![0x0033_2211]);
        // Clearing the per-HWND entry on WM_DESTROY preserves last_hwnd_frame for capture.
        clear_hwnd_frame(hwnd);
        assert!(snapshot_hwnd_frame(hwnd).is_none());
        assert!(last_hwnd_frame().is_some());

        let rgba_frame = D2d1HwndFrame {
            width: 1,
            height: 1,
            is_bgra: false,
            pixels: vec![0xAA, 0xBB, 0xCC, 0xFF],
        };
        assert_eq!(rgba_frame.to_xrgb(), vec![0x00AA_BBCC]);
    }

    #[test]
    fn publish_hwnd_frame_composites_client_area_preserving_chrome_and_statusbar() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let store = crate::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global();
        let hwnd = 0x5620_0001u64;
        let hdc = 0x5620_1001usize;
        let client_w = 240u32;
        let client_h = 160u32;
        let status_h = 22u32;
        let menu_items = vec!["&File".to_owned(), "&View".to_owned(), "&Help".to_owned()];
        let controls = vec![crate::win64_os_ext::gdi_raster::DialogPaintControl {
            id: 2001,
            kind: crate::win64_os_ext::gdi_raster::DialogControlKind::StatusBar,
            text: "Ready".to_owned(),
            x: 0,
            y: (client_h - status_h) as i32,
            w: client_w as i32,
            h: status_h as i32,
            checked: false,
            visible: true,
            enabled: true,
            multiline: false,
        }];
        crate::win64_os_ext::gdi_raster::render_win32_toplevel_surface_with_bg(
            store,
            hdc,
            "D2D Studio",
            &menu_items,
            client_w,
            client_h,
            &controls,
            None,
        );
        let ox = crate::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER;
        let oy = crate::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER
            + crate::win64_os_ext::gdi_raster::DIALOG_CAPTION_HEIGHT
            + crate::win64_os_ext::gdi_raster::MENU_BAR_HEIGHT;
        store.record_hwnd_client_layout(
            hwnd,
            crate::win64_os_ext::gdi_framebuffer::HwndClientLayout {
                hdc,
                origin_x: ox,
                origin_y: oy,
                width: client_w,
                height: client_h,
                bottom_reserved: status_h,
            },
        );
        let (_, _, before) = store.snapshot(hdc).expect("toplevel snapshot");
        let w_total =
            (client_w as i32 + crate::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER * 2) as usize;
        // Solid teal BGRA frame covering the entire client height (should be clipped above StatusBar).
        let mut pixels = Vec::with_capacity((client_w * client_h * 4) as usize);
        for _ in 0..(client_w * client_h) {
            pixels.extend_from_slice(&[0x77, 0xAA, 0x11, 0xFF]);
        }
        publish_hwnd_frame(
            hwnd,
            D2d1HwndFrame {
                width: client_w,
                height: client_h,
                is_bgra: true,
                pixels,
            },
        );
        let (_, _, after) = store.snapshot(hdc).expect("composited snapshot");
        // Titlebar row and menu bar row must be unchanged.
        let title_row_end = (crate::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER
            + crate::win64_os_ext::gdi_raster::DIALOG_CAPTION_HEIGHT)
            as usize
            * w_total;
        assert_eq!(&before[..title_row_end], &after[..title_row_end]);
        let menu_row_end = (oy as usize) * w_total;
        assert_eq!(
            &before[title_row_end..menu_row_end],
            &after[title_row_end..menu_row_end]
        );
        // Client interior must contain the composited teal color (0x0011_AA77).
        let client_sample = after[(oy as usize + 10) * w_total + (ox as usize + 10)] & 0x00FF_FFFF;
        assert_eq!(client_sample, 0x0011_AA77);
        // Bottom StatusBar rows must remain untouched.
        let status_row_start = (oy as usize + (client_h - status_h) as usize) * w_total;
        let status_row_end = (oy as usize + client_h as usize) * w_total;
        assert_eq!(
            &before[status_row_start..status_row_end],
            &after[status_row_start..status_row_end]
        );
        // last_hwnd_frame remains populated.
        assert!(last_hwnd_frame().is_some());
        clear_hwnd_frame(hwnd);
        store.clear_hwnd_client_layout(hwnd);
        store.clear_dc(hdc);
    }

    #[test]
    fn entry477_draw_text_layout_per_range_drawing_effect_colors() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let (w, h) = (260u32, 90u32);
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_hwnd(
                    fac,
                    &D2d1RenderTargetProperties::default(),
                    &D2d1HwndRenderTargetProperties {
                        hwnd: ptr::null_mut(),
                        pixel_size: D2d1SizeU {
                            width: w,
                            height: h,
                        },
                        present_options: 0,
                    },
                    &mut rt,
                )
            },
            S_OK
        );

        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let draw_tl: abi!(fn(*mut c_void, D2d1Point2F, *mut c_void, *mut c_void, u32)) =
            unsafe { vslot(rt, 28) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };

        let mk_color = |r, g, b| D2d1ColorF { r, g, b, a: 1.0 };
        let mut br_default: *mut c_void = ptr::null_mut();
        let mut br_red: *mut c_void = ptr::null_mut();
        let mut br_blue: *mut c_void = ptr::null_mut();
        let green = mk_color(0.0, 1.0, 0.0);
        let red = mk_color(1.0, 0.0, 0.0);
        let blue = mk_color(0.0, 0.0, 1.0);
        assert_eq!(
            unsafe { create_solid(rt, &green, ptr::null(), &mut br_default) },
            S_OK
        );
        assert_eq!(
            unsafe { create_solid(rt, &red, ptr::null(), &mut br_red) },
            S_OK
        );
        assert_eq!(
            unsafe { create_solid(rt, &blue, ptr::null(), &mut br_blue) },
            S_OK
        );

        let mut dw_fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::dwrite_com::hle_dwrite_create_factory(
                    crate::dwrite_com::DWRITE_FACTORY_TYPE_SHARED,
                    &crate::dwrite_com::IID_IDWRITE_FACTORY,
                    &mut dw_fac,
                )
            },
            S_OK
        );
        let create_tf: abi!(
            fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(dw_fac, 15) };
        let create_tl: abi!(
            fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(dw_fac, 18) };
        let fam_w: Vec<u16> = "AnotherLayer Sans\0".encode_utf16().collect();
        let loc_w: Vec<u16> = "en-us\0".encode_utf16().collect();
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    dw_fac,
                    fam_w.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    28.0,
                    loc_w.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let txt: Vec<u16> = "AAA BBB CCC".encode_utf16().collect();
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    dw_fac,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    240.0,
                    80.0,
                    &mut tl,
                )
            },
            S_OK
        );
        let set_ul: abi!(fn(*mut c_void, i32, crate::dwrite_com::DwriteTextRange) -> i32) =
            unsafe { vslot(tl, 36) };
        let set_eff: abi!(fn(*mut c_void, *mut c_void, crate::dwrite_com::DwriteTextRange) -> i32) =
            unsafe { vslot(tl, 38) };
        let r0 = crate::dwrite_com::DwriteTextRange {
            start_position: 0,
            length: 3,
        };
        let r1 = crate::dwrite_com::DwriteTextRange {
            start_position: 4,
            length: 3,
        };
        assert_eq!(unsafe { set_ul(tl, 1, r0) }, S_OK);
        assert_eq!(unsafe { set_eff(tl, br_red, r0) }, S_OK);
        assert_eq!(unsafe { set_eff(tl, br_blue, r1) }, S_OK);

        let bg = D2d1ColorF::default();
        unsafe {
            begin_draw(rt);
            clear(rt, &bg);
            draw_tl(rt, D2d1Point2F { x: 4.0, y: 10.0 }, tl, br_default, 0);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let (rw, rh, fmt, px) = unsafe { read_render_target_pixels(rt) }.unwrap();
        let is_bgra = fmt.format == DXGI_FORMAT_B8G8R8A8_UNORM;
        let mut has_red = false;
        let mut has_blue = false;
        let mut has_green = false;
        for y in 0..rh {
            for x in 0..rw {
                let p = pixel_at(&px, rw, x, y);
                if p[3] < 120 {
                    continue;
                }
                let (r, g, b) = if is_bgra {
                    (p[2], p[1], p[0])
                } else {
                    (p[0], p[1], p[2])
                };
                if r > 180 && g < 40 && b < 40 {
                    has_red = true;
                } else if b > 180 && g < 40 && r < 40 {
                    has_blue = true;
                } else if g > 180 && r < 40 && b < 40 {
                    has_green = true;
                }
            }
        }
        assert!(has_red, "expected red per-range drawing effect pixels");
        assert!(has_blue, "expected blue per-range drawing effect pixels");
        assert!(
            has_green,
            "expected default green brush pixels for unstyled range"
        );

        unsafe {
            release(tl);
            release(tf);
            release(dw_fac);
            release(br_blue);
            release(br_red);
            release(br_default);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn non_canonical_high_guest_ptrs_rejected() {
        let low = 0x0000_0000_0000_1000usize as *mut c_void;
        let high_non_canon = 0x645f_3fa8_0000_0000usize as *mut c_void;
        let kernel_hi = 0xFFFF_8000_0000_0000usize as *mut c_void;
        for bad in [ptr::null_mut(), low, high_non_canon, kernel_hi] {
            assert!(!is_valid_ptr(bad.cast_const()));
            assert!(!is_valid_mut_ptr(bad));
        }
    }

    #[test]
    fn entry658_nested_clips_multistop_gradients_path_bezier_arc_and_text_clip() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let (w, h) = (120u32, 120u32);
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d2d1_create_factory(
                    D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    &IID_ID2D1_FACTORY,
                    ptr::null(),
                    &mut fac,
                )
            },
            S_OK
        );
        let create_path: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(fac, 10) };
        let create_hwnd: abi!(
            fn(
                *mut c_void,
                *const D2d1RenderTargetProperties,
                *const D2d1HwndRenderTargetProperties,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(fac, 14) };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_hwnd(
                    fac,
                    &D2d1RenderTargetProperties::default(),
                    &D2d1HwndRenderTargetProperties {
                        hwnd: ptr::null_mut(),
                        pixel_size: D2d1SizeU {
                            width: w,
                            height: h,
                        },
                        present_options: 0,
                    },
                    &mut rt,
                )
            },
            S_OK
        );

        let create_solid: abi!(
            fn(*mut c_void, *const D2d1ColorF, *const D2d1BrushProperties, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 8) };
        let create_gsc: abi!(
            fn(*mut c_void, *const D2d1GradientStop, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(rt, 9) };
        let create_lgb: abi!(
            fn(
                *mut c_void,
                *const D2d1LinearGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 10) };
        let create_rgb: abi!(
            fn(
                *mut c_void,
                *const D2d1RadialGradientBrushProperties,
                *const D2d1BrushProperties,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(rt, 11) };
        let draw_line: abi!(
            fn(*mut c_void, D2d1Point2F, D2d1Point2F, *mut c_void, f32, *mut c_void)
        ) = unsafe { vslot(rt, 15) };
        let fill_rect: abi!(fn(*mut c_void, *const D2d1RectF, *mut c_void)) =
            unsafe { vslot(rt, 17) };
        let draw_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, f32, *mut c_void)) =
            unsafe { vslot(rt, 22) };
        let fill_geo: abi!(fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void)) =
            unsafe { vslot(rt, 23) };
        let draw_tl: abi!(fn(*mut c_void, D2d1Point2F, *mut c_void, *mut c_void, u32)) =
            unsafe { vslot(rt, 28) };
        let push_clip: abi!(fn(*mut c_void, *const D2d1RectF, u32)) = unsafe { vslot(rt, 45) };
        let pop_clip: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 46) };
        let clear: abi!(fn(*mut c_void, *const D2d1ColorF)) = unsafe { vslot(rt, 47) };
        let begin_draw: abi!(fn(*mut c_void)) = unsafe { vslot(rt, 48) };
        let end_draw: abi!(fn(*mut c_void, *mut u64, *mut u64) -> i32) = unsafe { vslot(rt, 49) };
        let release: abi!(fn(*mut c_void) -> u32) = unsafe { vslot(fac, 2) };

        let read_rgba = |x: u32, y: u32| -> [u8; 4] {
            let (_, state) = rt_parts(rt).unwrap();
            let g = state.lock().unwrap();
            let s = g.surface.lock().unwrap();
            let is_bgra = s.format.format != DXGI_FORMAT_R8G8B8A8_UNORM;
            let off = ((y * s.width + x) * 4) as usize;
            if is_bgra {
                [
                    s.pixels[off + 2],
                    s.pixels[off + 1],
                    s.pixels[off],
                    s.pixels[off + 3],
                ]
            } else {
                [
                    s.pixels[off],
                    s.pixels[off + 1],
                    s.pixels[off + 2],
                    s.pixels[off + 3],
                ]
            }
        };

        let black = D2d1ColorF {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let white = D2d1ColorF {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        let red = D2d1ColorF {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let mut white_br: *mut c_void = ptr::null_mut();
        let mut red_br: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_solid(rt, &white, ptr::null(), &mut white_br) },
            S_OK
        );
        assert_eq!(
            unsafe { create_solid(rt, &red, ptr::null(), &mut red_br) },
            S_OK
        );

        let full = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: w as f32,
            bottom: h as f32,
        };

        // 1. Nested 3-level PushAxisAlignedClip clips fill + stroke + disjoint inner clip.
        unsafe {
            begin_draw(rt);
            clear(rt, &black);
            push_clip(
                rt,
                &D2d1RectF {
                    left: 10.0,
                    top: 10.0,
                    right: 90.0,
                    bottom: 90.0,
                },
                0,
            );
            push_clip(
                rt,
                &D2d1RectF {
                    left: 20.0,
                    top: 30.0,
                    right: 70.0,
                    bottom: 80.0,
                },
                0,
            );
            push_clip(
                rt,
                &D2d1RectF {
                    left: 40.0,
                    top: 20.0,
                    right: 60.0,
                    bottom: 60.0,
                },
                0,
            );
            // Effective intersection: [40..60, 30..60].
            fill_rect(rt, &full, white_br);
            draw_line(
                rt,
                D2d1Point2F { x: 0.0, y: 45.0 },
                D2d1Point2F { x: 119.0, y: 45.0 },
                red_br,
                4.0,
                ptr::null_mut(),
            );
            // Disjoint inner clip: nothing drawn.
            push_clip(
                rt,
                &D2d1RectF {
                    left: 80.0,
                    top: 80.0,
                    right: 110.0,
                    bottom: 110.0,
                },
                0,
            );
            fill_rect(rt, &full, red_br);
            pop_clip(rt);
            pop_clip(rt);
            pop_clip(rt);
            pop_clip(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        assert_eq!(read_rgba(50, 45)[0], 255); // inside intersection, red line
        assert_eq!(read_rgba(50, 45)[1], 0);
        assert_eq!(read_rgba(50, 35), [255, 255, 255, 255]); // inside intersection, white fill
        assert_eq!(read_rgba(35, 45), [0, 0, 0, 255]); // outside innermost clip
        assert_eq!(read_rgba(50, 25), [0, 0, 0, 255]); // outside middle clip
        assert_eq!(read_rgba(95, 95), [0, 0, 0, 255]); // disjoint clip stayed black

        // 2. Multi-stop linear & radial gradients (red @ 0.0 -> green @ 0.5 -> blue @ 1.0).
        let stops = [
            D2d1GradientStop {
                position: 0.0,
                color: D2d1ColorF {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 0.5,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 1.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            D2d1GradientStop {
                position: 1.0,
                color: D2d1ColorF {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let mut gsc: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_gsc(
                    rt,
                    stops.as_ptr(),
                    3,
                    D2D1_GAMMA_2_2,
                    D2D1_EXTEND_MODE_CLAMP,
                    &mut gsc,
                )
            },
            S_OK
        );
        let mut lgb: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_lgb(
                    rt,
                    &D2d1LinearGradientBrushProperties {
                        start_point: D2d1Point2F { x: 0.0, y: 0.0 },
                        end_point: D2d1Point2F { x: 100.0, y: 0.0 },
                    },
                    &D2d1BrushProperties {
                        opacity: f32::NAN,
                        transform: D2d1Matrix3x2F::identity(),
                    },
                    gsc,
                    &mut lgb,
                )
            },
            S_OK
        );
        unsafe {
            begin_draw(rt);
            clear(rt, &black);
            fill_rect(rt, &full, lgb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let lin_mid = read_rgba(50, 10);
        let lin_q1 = read_rgba(25, 10);
        let lin_q3 = read_rgba(75, 10);
        assert!(
            lin_mid[1] > 230 && lin_mid[0] < 20 && lin_mid[2] < 20,
            "expected green mid, got {lin_mid:?}"
        );
        assert!(
            lin_q1[0] > 100 && lin_q1[1] > 100 && lin_q1[2] < 20,
            "expected red-green blend, got {lin_q1:?}"
        );
        assert!(
            lin_q3[1] > 100 && lin_q3[2] > 100 && lin_q3[0] < 20,
            "expected green-blue blend, got {lin_q3:?}"
        );

        let mut rgb: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_rgb(
                    rt,
                    &D2d1RadialGradientBrushProperties {
                        center: D2d1Point2F { x: 60.0, y: 60.0 },
                        gradient_origin_offset: D2d1Point2F { x: 0.0, y: 0.0 },
                        radius_x: 40.0,
                        radius_y: 40.0,
                    },
                    ptr::null(),
                    gsc,
                    &mut rgb,
                )
            },
            S_OK
        );
        unsafe {
            begin_draw(rt);
            clear(rt, &black);
            fill_rect(rt, &full, rgb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        let rad_center = read_rgba(60, 60);
        let rad_mid = read_rgba(80, 60);
        let rad_outer = read_rgba(105, 60);
        assert!(
            rad_center[0] > 230 && rad_center[2] < 20,
            "radial center red: {rad_center:?}"
        );
        assert!(
            rad_mid[1] > 220 && rad_mid[0] < 30 && rad_mid[2] < 30,
            "radial mid green: {rad_mid:?}"
        );
        assert!(
            rad_outer[2] > 230 && rad_outer[0] < 20,
            "radial outer blue: {rad_outer:?}"
        );

        // 3. PathGeometry with AddLine + AddBezier + AddArc + post-Close immutability.
        let mut path: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_path(fac, &mut path) }, S_OK);
        let path_open: abi!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe { vslot(path, 17) };
        let path_seg_count: abi!(fn(*mut c_void, *mut u32) -> i32) = unsafe { vslot(path, 19) };
        let mut sink: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { path_open(path, &mut sink) }, S_OK);
        let begin_fig: abi!(fn(*mut c_void, D2d1Point2F, u32)) = unsafe { vslot(sink, 5) };
        let end_fig: abi!(fn(*mut c_void, u32)) = unsafe { vslot(sink, 8) };
        let close_sink: abi!(fn(*mut c_void) -> i32) = unsafe { vslot(sink, 9) };
        let add_line: abi!(fn(*mut c_void, D2d1Point2F)) = unsafe { vslot(sink, 10) };
        let add_bezier: abi!(fn(*mut c_void, *const D2d1BezierSegment)) =
            unsafe { vslot(sink, 11) };
        let add_arc: abi!(fn(*mut c_void, *const D2d1ArcSegment)) = unsafe { vslot(sink, 14) };
        unsafe {
            begin_fig(
                sink,
                D2d1Point2F { x: 20.0, y: 60.0 },
                D2D1_FIGURE_BEGIN_FILLED,
            );
            add_bezier(
                sink,
                &D2d1BezierSegment {
                    point1: D2d1Point2F { x: 20.0, y: 20.0 },
                    point2: D2d1Point2F { x: 80.0, y: 20.0 },
                    point3: D2d1Point2F { x: 80.0, y: 60.0 },
                },
            );
            add_arc(
                sink,
                &D2d1ArcSegment {
                    point: D2d1Point2F { x: 20.0, y: 60.0 },
                    size: D2d1SizeF {
                        width: 30.0,
                        height: 30.0,
                    },
                    rotation_angle: 0.0,
                    sweep_direction: 1, // D2D1_SWEEP_DIRECTION_CLOCKWISE
                    arc_size: 0,        // D2D1_ARC_SIZE_SMALL
                },
            );
            add_line(sink, D2d1Point2F { x: 20.0, y: 60.0 });
            end_fig(sink, D2D1_FIGURE_END_CLOSED);
            assert_eq!(close_sink(sink), S_OK);
            let mut segs_before = 0u32;
            assert_eq!(path_seg_count(path, &mut segs_before), S_OK);
            // Post-Close calls must be ignored.
            add_line(sink, D2d1Point2F { x: 0.0, y: 0.0 });
            let mut segs_after = 0u32;
            assert_eq!(path_seg_count(path, &mut segs_after), S_OK);
            assert_eq!(segs_before, segs_after);
        }
        unsafe {
            begin_draw(rt);
            clear(rt, &black);
            fill_geo(rt, path, white_br, ptr::null_mut());
            // NaN stroke width must be ignored safely without panicking.
            draw_geo(rt, path, red_br, f32::NAN, ptr::null_mut());
            draw_geo(rt, path, red_br, 3.0, ptr::null_mut());
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        assert_eq!(read_rgba(50, 50), [255, 255, 255, 255]); // inside Bezier+arc shape
        assert_eq!(read_rgba(50, 80), [255, 255, 255, 255]); // inside lower arc lobe
        assert_eq!(read_rgba(5, 5), [0, 0, 0, 255]); // outside

        // 4. DrawTextLayout clipped by both active PushAxisAlignedClip and CLIP option.
        let mut dw_fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::dwrite_com::hle_dwrite_create_factory(
                    crate::dwrite_com::DWRITE_FACTORY_TYPE_SHARED,
                    &crate::dwrite_com::IID_IDWRITE_FACTORY,
                    &mut dw_fac,
                )
            },
            S_OK
        );
        let dw_create_tf: abi!(
            fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { vslot(dw_fac, 15) };
        let dw_create_tl: abi!(
            fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
        ) = unsafe { vslot(dw_fac, 18) };
        let fam: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        let loc: Vec<u16> = "en-us\0".encode_utf16().collect();
        let txt: Vec<u16> = "MMMMMM".encode_utf16().collect();
        let mut tf: *mut c_void = ptr::null_mut();
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                dw_create_tf(
                    dw_fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    28.0,
                    loc.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                dw_create_tl(
                    dw_fac,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    50.0,
                    f32::INFINITY,
                    &mut tl,
                )
            },
            S_OK
        );
        unsafe {
            begin_draw(rt);
            clear(rt, &black);
            push_clip(
                rt,
                &D2d1RectF {
                    left: 10.0,
                    top: 10.0,
                    right: 80.0,
                    bottom: 80.0,
                },
                0,
            );
            draw_tl(
                rt,
                D2d1Point2F { x: 10.0, y: 12.0 },
                tl,
                white_br,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
            );
            pop_clip(rt);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        }
        // Any drawn pixel must stay within [10..60, 10..80] (intersection of push_clip & max_width=50).
        let mut saw_ink = false;
        for y in 0..h {
            for x in 0..w {
                let p = read_rgba(x, y);
                if p[0] > 0 || p[1] > 0 || p[2] > 0 {
                    saw_ink = true;
                    assert!(
                        (10..60).contains(&x) && (10..80).contains(&y),
                        "glyph pixel escaped clip intersection at ({x}, {y}): {p:?}"
                    );
                }
            }
        }
        assert!(
            saw_ink,
            "expected clipped text pixels inside [10..60, 10..80]"
        );

        unsafe {
            release(tl);
            release(tf);
            release(dw_fac);
            release(sink);
            release(path);
            release(rgb);
            release(lgb);
            release(gsc);
            release(red_br);
            release(white_br);
            release(rt);
            release(fac);
        }
    }

    #[test]
    fn d2d1_sret_methods_support_both_msvc_and_cinterface_abis() {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { d2d1_create_factory_core(0, &IID_ID2D1_FACTORY, ptr::null(), &mut fac) },
            S_OK
        );
        let props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 320,
                height: 240,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                fac_create_hwnd_rt_impl(fac, &props, &hwnd_props, &mut rt),
                S_OK
            );
        }

        let want = D2d1ColorF {
            r: 0.25,
            g: 0.5,
            b: 0.75,
            a: 1.0,
        };
        let mut brush: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                rt_create_solid_brush_impl(rt, &want, ptr::null(), &mut brush),
                S_OK
            );
            let brush_vtbl = (*brush.cast::<D2d1ComObject>()).lp_vtbl;
            let rt_vtbl = (*rt.cast::<D2d1ComObject>()).lp_vtbl;

            let mut c_msvc = D2d1ColorF::default();
            let mut c_swap = D2d1ColorF::default();
            assert_eq!(
                solid_brush_get_color_impl(brush, &mut c_msvc),
                &mut c_msvc as *mut _
            );
            assert_eq!(
                solid_brush_get_color_impl(
                    (&mut c_swap as *mut D2d1ColorF).cast(),
                    brush.cast::<D2d1ColorF>()
                ),
                &mut c_swap as *mut _
            );
            assert_eq!((*brush.cast::<D2d1ComObject>()).lp_vtbl, brush_vtbl);
            assert_eq!(c_msvc, want);
            assert_eq!(c_swap, want);

            let mut sz_msvc = D2d1SizeU::default();
            let mut sz_swap = D2d1SizeU::default();
            assert_eq!(
                rt_get_pixel_size_impl(rt, &mut sz_msvc),
                &mut sz_msvc as *mut _
            );
            assert_eq!(
                rt_get_pixel_size_impl(
                    (&mut sz_swap as *mut D2d1SizeU).cast(),
                    rt.cast::<D2d1SizeU>()
                ),
                &mut sz_swap as *mut _
            );
            assert_eq!((*rt.cast::<D2d1ComObject>()).lp_vtbl, rt_vtbl);
            assert_eq!(sz_msvc.width, 320);
            assert_eq!(sz_msvc.height, 240);
            assert_eq!(sz_swap.width, 320);
            assert_eq!(sz_swap.height, 240);

            unk_release_impl(brush);
            unk_release_impl(rt);
            unk_release_impl(fac);
        }
    }
}
