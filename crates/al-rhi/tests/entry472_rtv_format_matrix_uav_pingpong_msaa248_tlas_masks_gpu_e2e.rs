//! Entry #472: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. RTV format completeness matrix: clear, render, and readback across `R8_UNORM`,
//!    `R8_SNORM`, `R8G8_UNORM`, `R16_FLOAT`, `R16_UINT`, `R16G16_SINT`, `R32_FLOAT`,
//!    `R32_UINT`, `R32G32_FLOAT`, `R32G32B32A32_UINT`, `B8G8R8A8_UNORM`, and
//!    `B8G8R8A8_UNORM_SRGB` verifying exact channel swizzle (BGRA vs RGBA), signed/unsigned
//!    integer exactness, float precision, and sRGB encoding.
//! 2. Rapid UAV + subresource barrier ping-pong: an 8-mip x 4-slice `Texture2DArray` driven
//!    through 16 alternating compute UAV write -> UAV barrier (explicit resource and wildcard
//!    `resource_id = 0`) -> SRV read -> copy transitions verifying exact per-mip, per-slice
//!    output and zero synchronization hazards.
//! 3. Multi-sample-count MSAA (2x, 4x, and 8x gated cleanly on adapter supported sample counts)
//!    across `R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, and `D32_FLOAT` with sample-rate shading
//!    (`SV_SampleIndex`) and `ResolveSubresource` / `ResolveSubresourceRegion`.
//! 4. DXR TLAS multi-instance transform (3x4 rotation/scale/translation matrices),
//!    `InstanceMask`, `InstanceContributionToHitGroupIndex` (routing to 3 distinct ClosestHit
//!    hit groups), and instance flags (`TRIANGLE_CULL_DISABLE` vs `FRONT_COUNTERCLOCKWISE`,
//!    `FORCE_OPAQUE` vs `FORCE_NON_OPAQUE` with live `AnyHitKHR`) gated cleanly on RT pipeline
//!    support.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecEnhancedBarrier, D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolveMode,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_SINT: u32 = 38;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_R8_SNORM: u32 = 63;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_BARRIER_SYNC_COMPUTE_SHADING: u32 = 0x0000_0008;
const D3D12_BARRIER_SYNC_COPY: u32 = 0x0000_0020;
const D3D12_BARRIER_ACCESS_SHADER_RESOURCE: u32 = 0x0000_0008;
const D3D12_BARRIER_ACCESS_UNORDERED_ACCESS: u32 = 0x0000_0010;
const D3D12_BARRIER_ACCESS_COPY_DEST: u32 = 0x0000_0080;
const D3D12_BARRIER_ACCESS_COPY_SOURCE: u32 = 0x0000_0100;
const D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: u32 = 3;
const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: u32 = 2;
const D3D12_BARRIER_LAYOUT_COPY_SOURCE: u32 = 12;
const D3D12_BARRIER_LAYOUT_COPY_DEST: u32 = 13;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const D3D12_RESOLVE_MODE_DEPTH_MIN: u32 = 0x0000_0004;
const D3D12_RESOLVE_MODE_DEPTH_MAX: u32 = 0x0000_0008;
const D3D12_RESOLVE_MODE_DEPTH_SAMPLE_ZERO: u32 = 0x0000_0001;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry472_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_rt_pipeline: bool,
    supports_sample_rate_shading: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn init_env(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry472::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_sample_rate_shading = vk_dev.supports_sample_rate_shading();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry472::{label}] adapter={} vendor=0x{:x} fbColorSamples=0x{:x} fbDepthSamples=0x{:x} sampleRate={} rt={}",
        info.device_name,
        info.vendor_id,
        info.framebuffer_color_sample_counts,
        info.framebuffer_depth_sample_counts,
        supports_sample_rate_shading,
        supports_rt_pipeline,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_rt_pipeline,
        supports_sample_rate_shading,
    })
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn convert_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("[{label}] compile_hlsl_to_spirv({target}::{entry_point}) failed: {e}")
    });
    let raw_words = compiled.spirv.words;
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(raw_words)
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv_with_stats({target}) failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    if binding_shift == 0 {
        (opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
        (shifted, shifted_bindings)
    }
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn tex_2d(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn tex_2d_depth(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn tex_2d_msaa(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv: !is_depth,
        },
        placed_heap: None,
    }
}

fn tex_2d_array(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn rt_full(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn default_stencil_desc() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    }
}

fn find_readback(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    res.readback_buffers
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    let num_rts = if rtv_format != 0 {
        rtv_arr[0] = rtv_format;
        1
    } else {
        0
    };
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_desc(),
        back_stencil: default_stencil_desc(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [0x0F; 8],
        num_rts,
        rtv_formats: rtv_arr,
        dsv_format,
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits((sign << 31) | f_exp | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits((sign << 31) | f_exp | (mant << 13))
    }
}

fn linear_to_srgb_byte(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let encoded = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn unorm8_byte(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn snorm8_byte(c: f32) -> i8 {
    (c.clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0) as i8
}

fn assert_u8_near(actual: u8, expected: u8, tol: u8, ctx: &str) {
    let diff = actual.abs_diff(expected);
    assert!(
        diff <= tol,
        "{ctx}: got {actual} (0x{actual:02x}), expected {expected} (0x{expected:02x}), diff={diff} > tol={tol}"
    );
}

fn assert_i8_near(actual: i8, expected: i8, tol: i16, ctx: &str) {
    let diff = (i16::from(actual) - i16::from(expected)).abs();
    assert!(
        diff <= tol,
        "{ctx}: got {actual}, expected {expected}, diff={diff} > tol={tol}"
    );
}

const FULLSCREEN_VS_HLSL: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * 2.0 - 1.0, 0.5, 1.0);
}
"#;

// ============================================================================
// Test 1: RTV format completeness matrix (12 formats)
// ============================================================================

#[test]
fn entry472_rtv_format_matrix_clear_render_readback_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("rtv_matrix") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (PITCH * H) as u64;

    let (vs_spv, _vs_b) =
        compile_hlsl_stage("entry472_rtv_vs", FULLSCREEN_VS_HLSL, "VSMain", "vs_6_6", 0);

    #[derive(Clone, Copy)]
    enum ExpectedVal {
        Unorm8R(f32),
        Snorm8R(f32),
        Unorm8Rg(f32, f32),
        F16R(f32),
        U16R(u16),
        I16Rg(i16, i16),
        F32R(f32),
        U32R(u32),
        F32Rg(f32, f32),
        U32Rgba([u32; 4]),
        Bgra8([f32; 4]),
        Bgra8Srgb([f32; 4]),
    }

    struct FormatCase {
        name: &'static str,
        dxgi_format: u32,
        texel_bytes: usize,
        clear_color: [f32; 4],
        ps_hlsl: &'static str,
        expected_clear: ExpectedVal,
        expected_draw: ExpectedVal,
    }

    let cases = [
        FormatCase {
            name: "R8_UNORM",
            dxgi_format: DXGI_FORMAT_R8_UNORM,
            texel_bytes: 1,
            clear_color: [0.2, 0.0, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(0.75, 0.0, 0.0, 1.0); }",
            expected_clear: ExpectedVal::Unorm8R(0.2),
            expected_draw: ExpectedVal::Unorm8R(0.75),
        },
        FormatCase {
            name: "R8_SNORM",
            dxgi_format: DXGI_FORMAT_R8_SNORM,
            texel_bytes: 1,
            clear_color: [-0.5, 0.0, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(0.5, 0.0, 0.0, 1.0); }",
            expected_clear: ExpectedVal::Snorm8R(-0.5),
            expected_draw: ExpectedVal::Snorm8R(0.5),
        },
        FormatCase {
            name: "R8G8_UNORM",
            dxgi_format: DXGI_FORMAT_R8G8_UNORM,
            texel_bytes: 2,
            clear_color: [0.1, 0.9, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(0.8, 0.3, 0.0, 1.0); }",
            expected_clear: ExpectedVal::Unorm8Rg(0.1, 0.9),
            expected_draw: ExpectedVal::Unorm8Rg(0.8, 0.3),
        },
        FormatCase {
            name: "R16_FLOAT",
            dxgi_format: DXGI_FORMAT_R16_FLOAT,
            texel_bytes: 2,
            clear_color: [-1.75, 0.0, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(3.25, 0.0, 0.0, 1.0); }",
            expected_clear: ExpectedVal::F16R(-1.75),
            expected_draw: ExpectedVal::F16R(3.25),
        },
        FormatCase {
            name: "R16_UINT",
            dxgi_format: DXGI_FORMAT_R16_UINT,
            texel_bytes: 2,
            clear_color: [42.0, 0.0, 0.0, 0.0],
            ps_hlsl: "uint PSMain() : SV_Target0 { return 51234u; }",
            expected_clear: ExpectedVal::U16R(42),
            expected_draw: ExpectedVal::U16R(51234),
        },
        FormatCase {
            name: "R16G16_SINT",
            dxgi_format: DXGI_FORMAT_R16G16_SINT,
            texel_bytes: 4,
            clear_color: [-123.0, 456.0, 0.0, 0.0],
            ps_hlsl: "int2 PSMain() : SV_Target0 { return int2(-12345, 23456); }",
            expected_clear: ExpectedVal::I16Rg(-123, 456),
            expected_draw: ExpectedVal::I16Rg(-12345, 23456),
        },
        FormatCase {
            name: "R32_FLOAT",
            dxgi_format: DXGI_FORMAT_R32_FLOAT,
            texel_bytes: 4,
            clear_color: [-0.003_906_25, 0.0, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(123.45679, 0.0, 0.0, 1.0); }",
            expected_clear: ExpectedVal::F32R(-0.003_906_25),
            expected_draw: ExpectedVal::F32R(123.456_79),
        },
        FormatCase {
            name: "R32_UINT",
            dxgi_format: DXGI_FORMAT_R32_UINT,
            texel_bytes: 4,
            clear_color: [777.0, 0.0, 0.0, 0.0],
            ps_hlsl: "uint PSMain() : SV_Target0 { return 0xA55A1234u; }",
            expected_clear: ExpectedVal::U32R(777),
            expected_draw: ExpectedVal::U32R(0xA55A_1234),
        },
        FormatCase {
            name: "R32G32_FLOAT",
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            texel_bytes: 8,
            clear_color: [-1.5, 42.25, 0.0, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(3.1415927, -2.7182817, 0.0, 1.0); }",
            expected_clear: ExpectedVal::F32Rg(-1.5, 42.25),
            expected_draw: ExpectedVal::F32Rg(std::f32::consts::PI, -std::f32::consts::E),
        },
        FormatCase {
            name: "R32G32B32A32_UINT",
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            texel_bytes: 16,
            clear_color: [11.0, 22.0, 33.0, 44.0],
            ps_hlsl: "uint4 PSMain() : SV_Target0 { return uint4(0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u); }",
            expected_clear: ExpectedVal::U32Rgba([11, 22, 33, 44]),
            expected_draw: ExpectedVal::U32Rgba([0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]),
        },
        FormatCase {
            name: "B8G8R8A8_UNORM",
            dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM,
            texel_bytes: 4,
            clear_color: [0.2, 0.6, 0.9, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(0.8, 0.4, 0.1, 1.0); }",
            expected_clear: ExpectedVal::Bgra8([0.2, 0.6, 0.9, 1.0]),
            expected_draw: ExpectedVal::Bgra8([0.8, 0.4, 0.1, 1.0]),
        },
        FormatCase {
            name: "B8G8R8A8_UNORM_SRGB",
            dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            texel_bytes: 4,
            clear_color: [0.2, 0.5, 0.8, 1.0],
            ps_hlsl: "float4 PSMain() : SV_Target0 { return float4(0.15, 0.45, 0.75, 1.0); }",
            expected_clear: ExpectedVal::Bgra8Srgb([0.2, 0.5, 0.8, 1.0]),
            expected_draw: ExpectedVal::Bgra8Srgb([0.15, 0.45, 0.75, 1.0]),
        },
    ];

    for (idx, case) in cases.iter().enumerate() {
        let rt_id = 10_000 + (idx as u64) * 2;
        let rb_id = rt_id + 1;
        let pso_id = 20_000 + idx as u64;
        let (ps_spv, ps_b) = compile_hlsl_stage(
            &format!("entry472_rtv_{}", case.name),
            case.ps_hlsl,
            "PSMain",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let resources = vec![
            tex_2d(rt_id, W, H, case.dxgi_format),
            buf_spec(rb_id, RB_BYTES, false, true),
        ];
        let gfx_psos = vec![base_gfx_pso(
            pso_id,
            vs_spv.clone(),
            ps_spv,
            convert_bindings(&ps_b),
            case.dxgi_format,
            0,
        )];
        let commands = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: case.clear_color,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(rt_id)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            // Restrict draw to the left half so right half verifies ClearRtv.
            D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let result = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, RB_BYTES as usize)],
                &gfx_psos,
                &[],
                &commands,
                None,
            )
            .unwrap_or_else(|e| panic!("[{}] execute_batch failed: {e}", case.name));
        let data = find_readback(&result, rb_id);

        for y in 0..H {
            for x in 0..W {
                let off = (y * PITCH) as usize + (x as usize) * case.texel_bytes;
                let px = &data[off..off + case.texel_bytes];
                let expected = if x < W / 2 {
                    case.expected_draw
                } else {
                    case.expected_clear
                };
                let ctx = format!("{} ({x},{y})", case.name);
                match expected {
                    ExpectedVal::Unorm8R(r) => {
                        assert_u8_near(px[0], unorm8_byte(r), 1, &ctx);
                    }
                    ExpectedVal::Snorm8R(r) => {
                        assert_i8_near(px[0] as i8, snorm8_byte(r), 1, &ctx);
                    }
                    ExpectedVal::Unorm8Rg(r, g) => {
                        assert_u8_near(px[0], unorm8_byte(r), 1, &format!("{ctx}.r"));
                        assert_u8_near(px[1], unorm8_byte(g), 1, &format!("{ctx}.g"));
                    }
                    ExpectedVal::F16R(r) => {
                        let got = f16_bits_to_f32(u16::from_le_bytes([px[0], px[1]]));
                        assert!((got - r).abs() <= 1e-2, "{ctx}: got {got}, expected {r}");
                    }
                    ExpectedVal::U16R(v) => {
                        let got = u16::from_le_bytes([px[0], px[1]]);
                        assert_eq!(got, v, "{ctx}");
                    }
                    ExpectedVal::I16Rg(x_exp, y_exp) => {
                        let gx = i16::from_le_bytes([px[0], px[1]]);
                        let gy = i16::from_le_bytes([px[2], px[3]]);
                        assert_eq!((gx, gy), (x_exp, y_exp), "{ctx}");
                    }
                    ExpectedVal::F32R(r) => {
                        let got = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        assert!((got - r).abs() <= 1e-4, "{ctx}: got {got}, expected {r}");
                    }
                    ExpectedVal::U32R(v) => {
                        let got = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        assert_eq!(got, v, "{ctx}");
                    }
                    ExpectedVal::F32Rg(r, g) => {
                        let gr = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        let gg = f32::from_le_bytes([px[4], px[5], px[6], px[7]]);
                        assert!((gr - r).abs() <= 1e-4, "{ctx}.r: got {gr}, expected {r}");
                        assert!((gg - g).abs() <= 1e-4, "{ctx}.g: got {gg}, expected {g}");
                    }
                    ExpectedVal::U32Rgba(exp) => {
                        let got = [
                            u32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                            u32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                            u32::from_le_bytes([px[8], px[9], px[10], px[11]]),
                            u32::from_le_bytes([px[12], px[13], px[14], px[15]]),
                        ];
                        assert_eq!(got, exp, "{ctx}");
                    }
                    ExpectedVal::Bgra8([r, g, b, a]) => {
                        // Memory layout MUST be [B, G, R, A].
                        assert_u8_near(px[0], unorm8_byte(b), 1, &format!("{ctx}.b"));
                        assert_u8_near(px[1], unorm8_byte(g), 1, &format!("{ctx}.g"));
                        assert_u8_near(px[2], unorm8_byte(r), 1, &format!("{ctx}.r"));
                        assert_u8_near(px[3], unorm8_byte(a), 1, &format!("{ctx}.a"));
                    }
                    ExpectedVal::Bgra8Srgb([r, g, b, a]) => {
                        // Memory layout MUST be [srgb(B), srgb(G), srgb(R), linear A].
                        assert_u8_near(px[0], linear_to_srgb_byte(b), 1, &format!("{ctx}.b_srgb"));
                        assert_u8_near(px[1], linear_to_srgb_byte(g), 1, &format!("{ctx}.g_srgb"));
                        assert_u8_near(px[2], linear_to_srgb_byte(r), 1, &format!("{ctx}.r_srgb"));
                        assert_u8_near(px[3], unorm8_byte(a), 1, &format!("{ctx}.a"));
                    }
                }
            }
        }
        eprintln!("[entry472::rtv_matrix] PASS {}", case.name);
    }
}

// ============================================================================
// Test 2: Rapid UAV + subresource barrier ping-pong (8 mips x 4 slices, 16 rounds)
// ============================================================================

#[test]
fn entry472_uav_subresource_barrier_pingpong_tex2darray_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("uav_pingpong") else {
        return;
    };

    const BASE_DIM: u32 = 128;
    const MIPS: u32 = 8;
    const SLICES: u32 = 4;
    const ROUNDS: u32 = 16;

    const TEX_MAIN: u64 = 30_001;
    const TEX_SCRATCH: u64 = 30_002;
    const CB_PARAMS: u64 = 30_003;
    const BUF_CHECKSUMS: u64 = 30_004;
    const BUF_RB_MAIN: u64 = 30_005;
    const BUF_RB_SCRATCH: u64 = 30_006;

    const PSO_WRITE: u64 = 31_001;
    const PSO_READ: u64 = 31_002;

    let write_hlsl = r#"
cbuffer Params : register(b0) {
    uint g_round;
    uint g_mip;
    uint g_width;
    uint g_seed;
};
RWTexture2DArray<uint> g_out : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_width || tid.z >= 4) {
        return;
    }
    uint prev = (g_round >= 8) ? g_out[tid] : 0u;
    uint val = (prev ^ ((g_round + 1u) * 0x01010001u))
        + (g_mip * 0x00010000u)
        + (tid.z * 0x00001000u)
        + (tid.y * g_width + tid.x)
        + g_seed;
    g_out[tid] = val;
}
"#;

    let read_hlsl = r#"
cbuffer Params : register(b0) {
    uint g_round;
    uint g_mip;
    uint g_width;
    uint g_seed;
};
Texture2DArray<uint> g_tex : register(t0);
RWStructuredBuffer<uint> g_checksums : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= 4) {
        return;
    }
    uint sum = 0u;
    for (uint y = 0; y < g_width; ++y) {
        for (uint x = 0; x < g_width; ++x) {
            uint v = g_tex.Load(int4(x, y, s, 0));
            sum ^= (v + (x * 131u) + (y * 17u));
        }
    }
    g_checksums[g_round * 4 + s] = sum;
}
"#;

    let (write_spv, write_b) =
        compile_hlsl_stage("entry472_pp_write", write_hlsl, "CSMain", "cs_6_6", 0);
    let (read_spv, read_b) =
        compile_hlsl_stage("entry472_pp_read", read_hlsl, "CSMain", "cs_6_6", 0);

    let w_cb = find_binding(&write_b, DxbcBindingKind::ConstantBuffer, 0);
    let w_uav = find_binding(&write_b, DxbcBindingKind::StorageImage, 0);
    let r_cb = find_binding(&read_b, DxbcBindingKind::ConstantBuffer, 0);
    let r_srv = find_binding(&read_b, DxbcBindingKind::TextureSrv, 0);
    let r_out = find_binding(&read_b, DxbcBindingKind::StructuredUav, 0);

    // Precompute exact expected final mip contents and per-round SRV checksums.
    let mut cpu_mips: Vec<Vec<u32>> = (0..MIPS)
        .map(|m| {
            let dim = (BASE_DIM >> m).max(1);
            vec![0u32; (dim * dim * SLICES) as usize]
        })
        .collect();
    let mut expected_checksums = vec![0u32; (ROUNDS * SLICES) as usize];

    // Layout readback offsets for all 8 mips x 4 slices inside one buffer.
    let mut mip_offsets = [0u64; MIPS as usize];
    let mut mip_pitches = [0u32; MIPS as usize];
    let mut total_rb_bytes = 0u64;
    for m in 0..MIPS {
        let dim = (BASE_DIM >> m).max(1);
        let pitch = align_up_u32(dim * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        mip_pitches[m as usize] = pitch;
        mip_offsets[m as usize] = total_rb_bytes;
        total_rb_bytes += u64::from(pitch) * u64::from(dim) * u64::from(SLICES);
    }

    let resources = vec![
        tex_2d_array(
            TEX_MAIN,
            BASE_DIM,
            BASE_DIM,
            SLICES,
            MIPS,
            DXGI_FORMAT_R32_UINT,
        ),
        tex_2d_array(
            TEX_SCRATCH,
            BASE_DIM,
            BASE_DIM,
            SLICES,
            MIPS,
            DXGI_FORMAT_R32_UINT,
        ),
        buf_spec(CB_PARAMS, 256, true, false),
        buf_spec(BUF_CHECKSUMS, (ROUNDS * SLICES * 4) as u64, false, true),
        buf_spec(BUF_RB_MAIN, total_rb_bytes, false, true),
        buf_spec(BUF_RB_SCRATCH, total_rb_bytes, false, true),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_WRITE,
            cs_spirv: write_spv,
            bindings: convert_bindings(&write_b),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_READ,
            cs_spirv: read_spv,
            bindings: convert_bindings(&read_b),
        },
    ];

    let mut commands: Vec<D3d12ExecCommand> = Vec::new();
    for r in 0..ROUNDS {
        let m = r % MIPS;
        let dim = (BASE_DIM >> m).max(1);
        let seed = 0x1000u32.wrapping_add(r.wrapping_mul(37));
        let params = [r, m, dim, seed];

        // Update CPU oracle for this round.
        for s in 0..SLICES {
            let mut sum = 0u32;
            for y in 0..dim {
                for x in 0..dim {
                    let idx = ((s * dim + y) * dim + x) as usize;
                    let prev = if r >= 8 { cpu_mips[m as usize][idx] } else { 0 };
                    let val = (prev ^ ((r + 1).wrapping_mul(0x0101_0001)))
                        .wrapping_add(m.wrapping_mul(0x0001_0000))
                        .wrapping_add(s.wrapping_mul(0x0000_1000))
                        .wrapping_add(y * dim + x)
                        .wrapping_add(seed);
                    cpu_mips[m as usize][idx] = val;
                    sum ^= val
                        .wrapping_add(x.wrapping_mul(131))
                        .wrapping_add(y.wrapping_mul(17));
                }
            }
            expected_checksums[(r * SLICES + s) as usize] = sum;
        }

        // Transition target mip to UAV via EnhancedBarrier (split subresource tracking).
        commands.push(D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE
                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                resource_id: TEX_MAIN,
                subresources: [m, 1, 0, SLICES, 0, 1],
                flags: 0,
            }),
        ]));

        // Compute UAV write to mip `m` across all 4 slices.
        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_WRITE,
            x: dim,
            y: dim,
            z: SLICES,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: w_cb,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: params.to_vec(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: w_uav,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_MAIN,
                        mip_slice: m,
                        first_array_slice: 0,
                        array_size: SLICES,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    },
                },
            ],
        });

        // Alternate explicit resource UAV barrier and wildcard UAV barrier (resource_id = 0).
        let barrier_res_id = if r % 2 == 0 { TEX_MAIN } else { 0 };
        commands.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: barrier_res_id,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        });

        // Transition target mip to SRV via legacy/enhanced alternating barrier.
        if r % 2 == 0 {
            commands.push(D3d12ExecCommand::EnhancedBarriers(vec![
                D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                    sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                    resource_id: TEX_MAIN,
                    subresources: [m, 1, 0, SLICES, 0, 1],
                    flags: 0,
                }),
            ]));
        } else {
            commands.push(D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_MAIN,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            });
        }

        // Compute SRV read computing per-slice checksum for round `r`.
        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_READ,
            x: SLICES,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: r_cb,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: params.to_vec(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: r_srv,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_MAIN,
                        most_detailed_mip: m,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_UINT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: SLICES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: r_out,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_CHECKSUMS,
                        offset: 0,
                        size: (ROUNDS * SLICES * 4) as u64,
                    },
                },
            ],
        });

        // Transition target mip to COPY_SOURCE and copy all 4 slices into TEX_SCRATCH.
        commands.push(D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_COPY,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                resource_id: TEX_MAIN,
                subresources: [m, 1, 0, SLICES, 0, 1],
                flags: 0,
            }),
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY,
                sync_after: D3D12_BARRIER_SYNC_COPY,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
                access_after: D3D12_BARRIER_ACCESS_COPY_DEST,
                layout_before: D3D12_BARRIER_LAYOUT_COPY_DEST,
                layout_after: D3D12_BARRIER_LAYOUT_COPY_DEST,
                resource_id: TEX_SCRATCH,
                subresources: [m, 1, 0, SLICES, 0, 1],
                flags: 0,
            }),
        ]));
        for s in 0..SLICES {
            commands.push(D3d12ExecCommand::CopyTextureToTexture {
                dst_id: TEX_SCRATCH,
                src_id: TEX_MAIN,
                dst_mip: m,
                dst_array_slice: s,
                src_mip: m,
                src_array_slice: s,
            });
        }

        // Transition back to UNORDERED_ACCESS for the next round.
        commands.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: TEX_MAIN,
            before: D3D12_RESOURCE_STATE_COPY_SOURCE,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        });
    }

    // Read back all 8 mips x 4 slices from both TEX_MAIN and TEX_SCRATCH.
    commands.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: TEX_MAIN,
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    commands.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: TEX_SCRATCH,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    for m in 0..MIPS {
        let dim = (BASE_DIM >> m).max(1);
        let pitch = mip_pitches[m as usize];
        let slice_bytes = u64::from(pitch) * u64::from(dim);
        for s in 0..SLICES {
            let off = mip_offsets[m as usize] + u64::from(s) * slice_bytes;
            commands.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: BUF_RB_MAIN,
                dst_offset: off,
                row_pitch: pitch,
                width: dim,
                height: dim,
                src_tex_id: TEX_MAIN,
                src_mip: m,
                src_array_slice: s,
            });
            commands.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: BUF_RB_SCRATCH,
                dst_offset: off,
                row_pitch: pitch,
                width: dim,
                height: dim,
                src_tex_id: TEX_SCRATCH,
                src_mip: m,
                src_array_slice: s,
            });
        }
    }

    let result = env
        .exec
        .execute_batch(
            &resources,
            &[(CB_PARAMS, &[0u8; 256])],
            &[
                (BUF_CHECKSUMS, (ROUNDS * SLICES * 4) as usize),
                (BUF_RB_MAIN, total_rb_bytes as usize),
                (BUF_RB_SCRATCH, total_rb_bytes as usize),
            ],
            &[],
            &cmp_psos,
            &commands,
            None,
        )
        .expect("entry472 ping-pong batch failed");

    let csum_bytes = find_readback(&result, BUF_CHECKSUMS);
    for r in 0..ROUNDS {
        for s in 0..SLICES {
            let i = (r * SLICES + s) as usize;
            let got = u32::from_le_bytes(csum_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(
                got, expected_checksums[i],
                "round {r} slice {s} checksum mismatch (got 0x{got:08x}, expected 0x{:08x})",
                expected_checksums[i]
            );
        }
    }

    let main_bytes = find_readback(&result, BUF_RB_MAIN);
    let scratch_bytes = find_readback(&result, BUF_RB_SCRATCH);
    for m in 0..MIPS {
        let dim = (BASE_DIM >> m).max(1);
        let pitch = mip_pitches[m as usize];
        let slice_bytes = u64::from(pitch) * u64::from(dim);
        for s in 0..SLICES {
            let base_off = mip_offsets[m as usize] + u64::from(s) * slice_bytes;
            for y in 0..dim {
                for x in 0..dim {
                    let b_off = (base_off + u64::from(y * pitch + x * 4)) as usize;
                    let exp = cpu_mips[m as usize][((s * dim + y) * dim + x) as usize];
                    let got_m =
                        u32::from_le_bytes(main_bytes[b_off..b_off + 4].try_into().unwrap());
                    let got_s =
                        u32::from_le_bytes(scratch_bytes[b_off..b_off + 4].try_into().unwrap());
                    assert_eq!(got_m, exp, "TEX_MAIN mip={m} slice={s} ({x},{y}) mismatch");
                    assert_eq!(
                        got_s, exp,
                        "TEX_SCRATCH mip={m} slice={s} ({x},{y}) mismatch"
                    );
                }
            }
        }
    }

    eprintln!(
        "[entry472::uav_pingpong] PASS rounds={ROUNDS} mips={MIPS} slices={SLICES} vk_barriers={}",
        result.vk_barriers
    );
}

// ============================================================================
// Test 3: MSAA 2x / 4x / 8x with SV_SampleIndex and ResolveSubresource[Region]
// ============================================================================

#[test]
fn entry472_msaa_2x_4x_8x_sample_rate_resolve_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("msaa248") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (PITCH * H) as u64;

    let color_mask = env.info.framebuffer_color_sample_counts;
    let depth_mask = env.info.framebuffer_depth_sample_counts;
    let depth_resolve_modes = env.info.supported_depth_resolve_modes;
    assert!(
        (color_mask & (2 | 4 | 8)) != 0 && (depth_mask & (2 | 4 | 8)) != 0,
        "expected adapter to support at least one MSAA sample count in 2x/4x/8x (color=0x{color_mask:x}, depth=0x{depth_mask:x})"
    );

    let (vs_spv, _) = compile_hlsl_stage(
        "entry472_msaa_vs",
        FULLSCREEN_VS_HLSL,
        "VSMain",
        "vs_6_6",
        0,
    );
    let mut tested_color = 0u32;
    let mut tested_depth = 0u32;

    for &samples in &[2u32, 4u32, 8u32] {
        // Color formats: R8G8B8A8_UNORM and R16G16B16A16_FLOAT.
        if (color_mask & samples) != 0 {
            let ps_hlsl = if env.supports_sample_rate_shading {
                format!(
                    r#"
float4 PSMain(uint sid : SV_SampleIndex) : SV_Target0 {{
    float v = (float(sid) + 0.5) / float({samples});
    return float4(v, 1.0 - v, float(sid & 1u), 1.0);
}}
"#
                )
            } else {
                "float4 PSMain() : SV_Target0 { return float4(0.5, 0.5, 0.5, 1.0); }".to_string()
            };
            let (ps_spv, ps_b) = compile_hlsl_stage(
                &format!("entry472_msaa_col_{samples}x"),
                &ps_hlsl,
                "PSMain",
                "ps_6_6",
                PS_SPIRV_BINDING_OFFSET,
            );

            for &(fmt_name, dxgi_fmt, texel_bytes) in &[
                ("R8G8B8A8_UNORM", DXGI_FORMAT_R8G8B8A8_UNORM, 4usize),
                ("R16G16B16A16_FLOAT", DXGI_FORMAT_R16G16B16A16_FLOAT, 8usize),
            ] {
                let id_base = 40_000 + u64::from(samples) * 100 + u64::from(dxgi_fmt);
                let msaa_id = id_base;
                let res_full_id = id_base + 1;
                let res_reg_id = id_base + 2;
                let rb_full_id = id_base + 3;
                let rb_reg_id = id_base + 4;
                let pso_id = 50_000 + u64::from(samples) * 100 + u64::from(dxgi_fmt);

                let mut pso = base_gfx_pso(
                    pso_id,
                    vs_spv.clone(),
                    ps_spv.clone(),
                    convert_bindings(&ps_b),
                    dxgi_fmt,
                    0,
                );
                pso.sample_count = samples;
                if env.supports_sample_rate_shading {
                    env.exec.set_graphics_pso_ext(
                        pso_id,
                        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
                    );
                }

                let resources = vec![
                    tex_2d_msaa(msaa_id, W, H, samples, dxgi_fmt, false),
                    tex_2d(res_full_id, W, H, dxgi_fmt),
                    tex_2d(res_reg_id, W, H, dxgi_fmt),
                    buf_spec(rb_full_id, RB_BYTES, false, true),
                    buf_spec(rb_reg_id, RB_BYTES, false, true),
                ];

                let commands = vec![
                    D3d12ExecCommand::ClearRtv {
                        resource_id: msaa_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::ClearRtv {
                        resource_id: res_reg_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.1, 0.2, 0.8, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(msaa_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                    D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: Vec::new(),
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::ResolveSubresource {
                        dst_id: res_full_id,
                        dst_mip: 0,
                        dst_array_slice: 0,
                        dst_offset: [0, 0],
                        src_id: msaa_id,
                        src_mip: 0,
                        src_array_slice: 0,
                        src_offset: [0, 0],
                        extent: [W, H],
                    },
                    D3d12ExecCommand::ResolveSubresourceRegion {
                        dst_id: res_reg_id,
                        dst_mip: 0,
                        dst_array_slice: 0,
                        dst_offset: [2, 2],
                        src_id: msaa_id,
                        src_mip: 0,
                        src_array_slice: 0,
                        src_offset: [4, 4],
                        extent: [8, 8],
                        mode: D3d12ExecResolveMode::Average,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_full_id,
                        dst_offset: 0,
                        row_pitch: PITCH,
                        width: W,
                        height: H,
                        src_tex_id: res_full_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_reg_id,
                        dst_offset: 0,
                        row_pitch: PITCH,
                        width: W,
                        height: H,
                        src_tex_id: res_reg_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ];

                let result = env
                    .exec
                    .execute_batch(
                        &resources,
                        &[],
                        &[
                            (rb_full_id, RB_BYTES as usize),
                            (rb_reg_id, RB_BYTES as usize),
                        ],
                        &[pso],
                        &[],
                        &commands,
                        None,
                    )
                    .unwrap_or_else(|e| panic!("[{fmt_name} {samples}x] failed: {e}"));

                let decode = |bytes: &[u8]| -> [f32; 4] {
                    if dxgi_fmt == DXGI_FORMAT_R8G8B8A8_UNORM {
                        [
                            f32::from(bytes[0]) / 255.0,
                            f32::from(bytes[1]) / 255.0,
                            f32::from(bytes[2]) / 255.0,
                            f32::from(bytes[3]) / 255.0,
                        ]
                    } else {
                        [
                            f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
                            f16_bits_to_f32(u16::from_le_bytes([bytes[2], bytes[3]])),
                            f16_bits_to_f32(u16::from_le_bytes([bytes[4], bytes[5]])),
                            f16_bits_to_f32(u16::from_le_bytes([bytes[6], bytes[7]])),
                        ]
                    }
                };

                let full_data = find_readback(&result, rb_full_id);
                let reg_data = find_readback(&result, rb_reg_id);
                for y in 0..H {
                    for x in 0..W {
                        let off = (y * PITCH) as usize + (x as usize) * texel_bytes;
                        let pf = decode(&full_data[off..off + texel_bytes]);
                        for c in 0..3 {
                            assert!(
                                (pf[c] - 0.5).abs() <= 0.03,
                                "{fmt_name} {samples}x full ({x},{y}) c={c}: got {}, expected 0.5 (full={pf:?})",
                                pf[c]
                            );
                        }
                        assert!((pf[3] - 1.0).abs() <= 0.02);

                        let pr = decode(&reg_data[off..off + texel_bytes]);
                        let inside = (2..10).contains(&x) && (2..10).contains(&y);
                        let exp = if inside {
                            [0.5, 0.5, 0.5, 1.0]
                        } else {
                            [0.1, 0.2, 0.8, 1.0]
                        };
                        for c in 0..4 {
                            assert!(
                                (pr[c] - exp[c]).abs() <= 0.03,
                                "{fmt_name} {samples}x region ({x},{y}) inside={inside} c={c}: got {}, expected {}",
                                pr[c],
                                exp[c]
                            );
                        }
                    }
                }
                eprintln!("[entry472::msaa248] PASS color {fmt_name} {samples}x");
            }
            tested_color += 1;
        } else {
            eprintln!(
                "[entry472::msaa248] SKIP color {samples}x (fbColorSampleCounts=0x{color_mask:x})"
            );
        }

        // Depth format: D32_FLOAT with SV_SampleIndex -> SV_Depth and Min/Max/SampleZero resolve.
        if (depth_mask & samples) != 0 && depth_resolve_modes != 0 {
            let depth_ps_hlsl = if env.supports_sample_rate_shading {
                r#"
float PSMain(uint sid : SV_SampleIndex) : SV_Depth {
    return 0.20 + 0.08 * float(sid);
}
"#
            } else {
                "float PSMain() : SV_Depth { return 0.25; }"
            };
            let (dps_spv, dps_b) = compile_hlsl_stage(
                &format!("entry472_msaa_depth_{samples}x"),
                depth_ps_hlsl,
                "PSMain",
                "ps_6_6",
                PS_SPIRV_BINDING_OFFSET,
            );

            let modes: &[(D3d12ExecResolveMode, u32, f32)] = &[
                (
                    D3d12ExecResolveMode::Min,
                    D3D12_RESOLVE_MODE_DEPTH_MIN,
                    0.20,
                ),
                (
                    D3d12ExecResolveMode::Max,
                    D3D12_RESOLVE_MODE_DEPTH_MAX,
                    if env.supports_sample_rate_shading {
                        0.20 + 0.08 * (samples - 1) as f32
                    } else {
                        0.25
                    },
                ),
                (
                    D3d12ExecResolveMode::SampleZero,
                    D3D12_RESOLVE_MODE_DEPTH_SAMPLE_ZERO,
                    if env.supports_sample_rate_shading {
                        0.20
                    } else {
                        0.25
                    },
                ),
            ];

            for &(mode, req_bit, exp_depth) in modes {
                if (depth_resolve_modes & req_bit) == 0 {
                    continue;
                }
                let id_base = 60_000 + u64::from(samples) * 100 + u64::from(mode as u32) * 10;
                let msaa_d = id_base;
                let dst_d = id_base + 1;
                let rb_d = id_base + 2;
                let pso_id = 70_000 + u64::from(samples) * 10 + u64::from(mode as u32);

                let mut pso = base_gfx_pso(
                    pso_id,
                    vs_spv.clone(),
                    dps_spv.clone(),
                    convert_bindings(&dps_b),
                    0,
                    DXGI_FORMAT_D32_FLOAT,
                );
                pso.sample_count = samples;
                if env.supports_sample_rate_shading {
                    env.exec.set_graphics_pso_ext(
                        pso_id,
                        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
                    );
                }

                let resources = vec![
                    tex_2d_msaa(msaa_d, W, H, samples, DXGI_FORMAT_D32_FLOAT, true),
                    tex_2d_depth(dst_d, W, H, DXGI_FORMAT_D32_FLOAT),
                    buf_spec(rb_d, RB_BYTES, false, true),
                ];

                let commands = vec![
                    D3d12ExecCommand::ClearDsv {
                        resource_id: msaa_d,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        clear_flags: 1,
                        depth: 1.0,
                        stencil: 0,
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::ClearDsv {
                        resource_id: dst_d,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        clear_flags: 1,
                        depth: 0.95,
                        stencil: 0,
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: Vec::new(),
                        dsv: Some(rt_full(msaa_d)),
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                    D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: Vec::new(),
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    // Dynamic rendering depth resolve requires src_offset == dst_offset.
                    D3d12ExecCommand::ResolveSubresourceRegion {
                        dst_id: dst_d,
                        dst_mip: 0,
                        dst_array_slice: 0,
                        dst_offset: [4, 4],
                        src_id: msaa_d,
                        src_mip: 0,
                        src_array_slice: 0,
                        src_offset: [4, 4],
                        extent: [8, 8],
                        mode,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_d,
                        dst_offset: 0,
                        row_pitch: PITCH,
                        width: W,
                        height: H,
                        src_tex_id: dst_d,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ];

                let result = env
                    .exec
                    .execute_batch(
                        &resources,
                        &[],
                        &[(rb_d, RB_BYTES as usize)],
                        &[pso],
                        &[],
                        &commands,
                        None,
                    )
                    .unwrap_or_else(|e| panic!("[D32_FLOAT {samples}x {mode:?}] failed: {e}"));
                let data = find_readback(&result, rb_d);
                for y in 0..H {
                    for x in 0..W {
                        let off = (y * PITCH + x * 4) as usize;
                        let got = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        let inside = (4..12).contains(&x) && (4..12).contains(&y);
                        let exp = if inside { exp_depth } else { 0.95 };
                        assert!(
                            (got - exp).abs() <= 1e-3,
                            "D32_FLOAT {samples}x {mode:?} ({x},{y}) inside={inside}: got {got}, expected {exp}"
                        );
                    }
                }
                eprintln!(
                    "[entry472::msaa248] PASS depth D32_FLOAT {samples}x {mode:?} exp={exp_depth}"
                );
            }
            tested_depth += 1;
        } else {
            eprintln!(
                "[entry472::msaa248] SKIP depth {samples}x (fbDepthSampleCounts=0x{depth_mask:x}, resolveModes=0x{depth_resolve_modes:x})"
            );
        }
    }

    assert!(tested_color > 0 && tested_depth > 0);
}

// ============================================================================
// Test 4: DXR TLAS transforms, InstanceMask, 3 hit groups, and instance flags
// ============================================================================

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;

const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_RAY_GEN_KHR: u32 = 5313;
const EXEC_ANY_HIT_KHR: u32 = 5315;
const EXEC_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MISS_KHR: u32 = 5317;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;

const MISS_TAG: u32 = 0xDEAD_0000;
const ANY_HIT_BIT: u32 = 0x0080_0000;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_4, 0, 0, 0],
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() as u32) + 1;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn emit_extension(&mut self, name: &str) {
        let ops = Self::encode_str(name);
        self.emit(OP_EXTENSION, &ops);
    }

    fn emit_entry_point(&mut self, exec_model: u32, func_id: u32, name: &str, interface: &[u32]) {
        let mut ops = Vec::with_capacity(2 + name.len() / 4 + 2 + interface.len());
        ops.push(exec_model);
        ops.push(func_id);
        ops.extend(Self::encode_str(name));
        ops.extend_from_slice(interface);
        self.emit(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds RayGen reading 8-word RayDesc records from binding 1:
/// `[origin.x, origin.y, origin.z, t_min, dir.x, dir.y, ray_flags, cull_mask | (sbt_off << 8)]`
/// (Wait: we use dir = (0, 0, 1), t_max = 100.0 so each ray is 8 u32s = 32 bytes!)
fn build_rt_raygen_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let v_lid = b.alloc_id();
    let v_payload = b.alloc_id();
    let v_tlas = b.alloc_id();
    let v_rays = b.alloc_id();
    let v_out = b.alloc_id();

    b.emit_entry_point(
        EXEC_RAY_GEN_KHR,
        main_fn,
        "main",
        &[v_lid, v_payload, v_tlas, v_rays, v_out],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_as = b.alloc_id();
    let ty_ray_rec = b.alloc_id();
    let ty_rta_ray = b.alloc_id();
    let ty_rays_ssbo = b.alloc_id();
    let ty_rta_u32 = b.alloc_id();
    let ty_out_ssbo = b.alloc_id();

    let ptr_in_uvec3 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let ptr_uc_as = b.alloc_id();
    let ptr_rays_ssbo = b.alloc_id();
    let ptr_ssbo_f32 = b.alloc_id();
    let ptr_ssbo_u32 = b.alloc_id();
    let ptr_out_ssbo = b.alloc_id();

    b.emit(OP_DECORATE, &[v_lid, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR]);
    b.emit(OP_DECORATE, &[v_tlas, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_tlas, DEC_BINDING, 0]);
    b.emit(OP_MEMBER_DECORATE, &[ty_ray_rec, 0, DEC_OFFSET, 0]); // ox
    b.emit(OP_MEMBER_DECORATE, &[ty_ray_rec, 1, DEC_OFFSET, 4]); // oy
    b.emit(OP_MEMBER_DECORATE, &[ty_ray_rec, 2, DEC_OFFSET, 8]); // ray_flags
    b.emit(OP_MEMBER_DECORATE, &[ty_ray_rec, 3, DEC_OFFSET, 12]); // cull_mask
    b.emit(OP_DECORATE, &[ty_rta_ray, DEC_ARRAY_STRIDE, 16]);
    b.emit(OP_DECORATE, &[ty_rays_ssbo, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[ty_rays_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[v_rays, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_rays, DEC_BINDING, 1]);
    b.emit(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_DECORATE, &[ty_out_ssbo, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[ty_out_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[v_out, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_out, DEC_BINDING, 2]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[ty_as]);
    b.emit(
        OP_TYPE_STRUCT,
        &[ty_ray_rec, ty_f32, ty_f32, ty_u32, ty_u32],
    );
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_ray, ty_ray_rec]);
    b.emit(OP_TYPE_STRUCT, &[ty_rays_ssbo, ty_rta_ray]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    b.emit(OP_TYPE_STRUCT, &[ty_out_ssbo, ty_rta_u32]);

    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    b.emit(OP_TYPE_POINTER, &[ptr_payload, SC_RAY_PAYLOAD_KHR, ty_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_uc_as, SC_UNIFORM_CONSTANT, ty_as]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_rays_ssbo, SC_STORAGE_BUFFER, ty_rays_ssbo],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo_f32, SC_STORAGE_BUFFER, ty_f32]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo_u32, SC_STORAGE_BUFFER, ty_u32]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_out_ssbo, SC_STORAGE_BUFFER, ty_out_ssbo],
    );

    let c_u0 = b.alloc_id();
    let c_u1 = b.alloc_id();
    let c_u2 = b.alloc_id();
    let c_u3 = b.alloc_id();
    let c_f0 = b.alloc_id();
    let c_f1 = b.alloc_id();
    let c_tmin = b.alloc_id();
    let c_tmax = b.alloc_id();
    let c_dir = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_u0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u2, 2]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u3, 3]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_tmin, 0.001f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_tmax, 100.0f32.to_bits()]);
    b.emit(OP_CONSTANT_COMPOSITE, &[ty_vec3, c_dir, c_f0, c_f0, c_f1]);

    b.emit(OP_VARIABLE, &[ptr_in_uvec3, v_lid, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_payload, v_payload, SC_RAY_PAYLOAD_KHR]);
    b.emit(OP_VARIABLE, &[ptr_uc_as, v_tlas, SC_UNIFORM_CONSTANT]);
    b.emit(OP_VARIABLE, &[ptr_rays_ssbo, v_rays, SC_STORAGE_BUFFER]);
    b.emit(OP_VARIABLE, &[ptr_out_ssbo, v_out, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let lbl = b.alloc_id();
    b.emit(OP_LABEL, &[lbl]);

    let lid = b.alloc_id();
    let idx = b.alloc_id();
    let p_ox = b.alloc_id();
    let p_oy = b.alloc_id();
    let p_fl = b.alloc_id();
    let p_mk = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let fl = b.alloc_id();
    let mk = b.alloc_id();
    let origin = b.alloc_id();
    let accel = b.alloc_id();
    let res = b.alloc_id();
    let p_dst = b.alloc_id();

    b.emit(OP_LOAD, &[ty_uvec3, lid, v_lid]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, idx, lid, 0]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_f32, p_ox, v_rays, c_u0, idx, c_u0],
    );
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_f32, p_oy, v_rays, c_u0, idx, c_u1],
    );
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_u32, p_fl, v_rays, c_u0, idx, c_u2],
    );
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_u32, p_mk, v_rays, c_u0, idx, c_u3],
    );
    b.emit(OP_LOAD, &[ty_f32, ox, p_ox]);
    b.emit(OP_LOAD, &[ty_f32, oy, p_oy]);
    b.emit(OP_LOAD, &[ty_u32, fl, p_fl]);
    b.emit(OP_LOAD, &[ty_u32, mk, p_mk]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[ty_vec3, origin, ox, oy, c_f0]);
    b.emit(OP_STORE, &[v_payload, c_u0]);
    b.emit(OP_LOAD, &[ty_as, accel, v_tlas]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            accel, fl, mk, c_u0, c_u0, c_u0, origin, c_tmin, c_dir, c_tmax, v_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, res, v_payload]);
    b.emit(OP_ACCESS_CHAIN, &[ptr_ssbo_u32, p_dst, v_out, c_u0, idx]);
    b.emit(OP_STORE, &[p_dst, res]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn build_rt_miss_spirv(miss_tag: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let v_payload = b.alloc_id();
    b.emit_entry_point(EXEC_MISS_KHR, main_fn, "main", &[v_payload]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_p = b.alloc_id();
    let c_val = b.alloc_id();
    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_p, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_CONSTANT, &[ty_u32, c_val, miss_tag]);
    b.emit(
        OP_VARIABLE,
        &[ptr_p, v_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let lbl = b.alloc_id();
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_STORE, &[v_payload, c_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn build_rt_any_hit_spirv(or_bit: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let v_payload = b.alloc_id();
    b.emit_entry_point(EXEC_ANY_HIT_KHR, main_fn, "main", &[v_payload]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_p = b.alloc_id();
    let c_bit = b.alloc_id();
    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_p, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_CONSTANT, &[ty_u32, c_bit, or_bit]);
    b.emit(
        OP_VARIABLE,
        &[ptr_p, v_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let lbl = b.alloc_id();
    let old = b.alloc_id();
    let next = b.alloc_id();
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_LOAD, &[ty_u32, old, v_payload]);
    b.emit(OP_BITWISE_OR, &[ty_u32, next, old, c_bit]);
    b.emit(OP_STORE, &[v_payload, next]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn build_rt_closest_hit_spirv(hg_tag: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let v_payload = b.alloc_id();
    let v_custom = b.alloc_id();
    b.emit_entry_point(
        EXEC_CLOSEST_HIT_KHR,
        main_fn,
        "main",
        &[v_payload, v_custom],
    );
    b.emit(
        OP_DECORATE,
        &[v_custom, DEC_BUILTIN, BUILTIN_INSTANCE_CUSTOM_INDEX_KHR],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_p = b.alloc_id();
    let ptr_in = b.alloc_id();
    let c_tag = b.alloc_id();
    let c_ah_mask = b.alloc_id();
    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_p, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_in, SC_INPUT, ty_u32]);
    b.emit(OP_CONSTANT, &[ty_u32, c_tag, hg_tag]);
    b.emit(OP_CONSTANT, &[ty_u32, c_ah_mask, ANY_HIT_BIT]);
    b.emit(
        OP_VARIABLE,
        &[ptr_p, v_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(OP_VARIABLE, &[ptr_in, v_custom, SC_INPUT]);

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let lbl = b.alloc_id();
    let old = b.alloc_id();
    let ah = b.alloc_id();
    let cidx = b.alloc_id();
    let t1 = b.alloc_id();
    let out = b.alloc_id();
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_LOAD, &[ty_u32, old, v_payload]);
    b.emit(OP_BITWISE_AND, &[ty_u32, ah, old, c_ah_mask]);
    b.emit(OP_LOAD, &[ty_u32, cidx, v_custom]);
    b.emit(OP_BITWISE_OR, &[ty_u32, t1, c_tag, ah]);
    b.emit(OP_BITWISE_OR, &[ty_u32, out, t1, cidx]);
    b.emit(OP_STORE, &[v_payload, out]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn pack_tlas_instance(
    transform: [[f32; 4]; 3],
    custom_index: u32,
    mask: u8,
    sbt_offset: u32,
    flags: u8,
) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (r, row) in transform.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            let off = (r * 4 + c) * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    let word12 = (custom_index & 0x00FF_FFFF) | (u32::from(mask) << 24);
    let word13 = (sbt_offset & 0x00FF_FFFF) | (u32::from(flags) << 24);
    out[48..52].copy_from_slice(&word12.to_le_bytes());
    out[52..56].copy_from_slice(&word13.to_le_bytes());
    // Bytes 56..64 are patched by D3d12VkExecutor from instance_blas_targets.
    out
}

#[test]
fn entry472_dxr_tlas_transforms_masks_hitgroups_flags_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxr_tlas") else {
        return;
    };
    if !env.supports_rt_pipeline {
        eprintln!("[entry472::dxr_tlas] SKIP: ray_tracing_pipeline unavailable");
        return;
    }

    let rgen_spv = build_rt_raygen_spirv();
    let miss_spv = build_rt_miss_spirv(MISS_TAG);
    let ah_spv = build_rt_any_hit_spirv(ANY_HIT_BIT);
    let ch0_spv = build_rt_closest_hit_spirv(0x1100_0000);
    let ch1_spv = build_rt_closest_hit_spirv(0x2200_0000);
    let ch2_spv = build_rt_closest_hit_spirv(0x3300_0000);

    for (name, words) in [
        ("rgen", &rgen_spv),
        ("miss", &miss_spv),
        ("ah", &ah_spv),
        ("ch0", &ch0_spv),
        ("ch1", &ch1_spv),
        ("ch2", &ch2_spv),
    ] {
        validate_spirv(words)
            .unwrap_or_else(|e| panic!("SPIR-V validation failed for {name}: {e}"));
    }

    const RT_PSO_ID: u64 = 80_001;
    let rgen_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 11,
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 2,
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
        D3d12ExecShaderBindingSpec {
            kind: 4,
            register: 0,
            space: 0,
            spirv_binding: 2,
        },
    ];
    let pso_spec = D3d12ExecRtPsoSpec {
        id: RT_PSO_ID,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_string(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rgen_spv,
                bindings: rgen_bindings,
            },
            D3d12ExecRtShaderSpec {
                export_name: "Miss".to_string(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: miss_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "AnyHit".to_string(),
                stage: D3d12ExecRtShaderStage::AnyHit,
                spirv: ah_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Ch0".to_string(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch0_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Ch1".to_string(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch1_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Ch2".to_string(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch2_spv,
                bindings: Vec::new(),
            },
        ],
        hit_groups: vec![
            D3d12ExecRtHitGroupSpec {
                name: "Hg0".to_string(),
                group_type: 0,
                closest_hit_export: Some("Ch0".to_string()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "Hg1".to_string(),
                group_type: 0,
                closest_hit_export: Some("Ch1".to_string()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "Hg2".to_string(),
                group_type: 0,
                closest_hit_export: Some("Ch2".to_string()),
                any_hit_export: Some("AnyHit".to_string()),
                intersection_export: None,
            },
        ],
        max_recursion_depth: 1,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso failed");
    assert_eq!(handles.len(), 5, "expected [RayGen, Miss, Hg0, Hg1, Hg2]");

    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGen"]),
        &[SbtRecord::handle_only(&handles["Miss"])],
        &[
            SbtRecord::handle_only(&handles["Hg0"]),
            SbtRecord::handle_only(&handles["Hg1"]),
            SbtRecord::handle_only(&handles["Hg2"]),
        ],
        &[],
    )
    .expect("pack_sbt_buffer failed");

    // Non-opaque single triangle in XY plane at z = 1: (0,0,1), (2,0,1), (0,2,1).
    let verts: [f32; 9] = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
    let vert_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const FLAG_CULL_DISABLE: u8 = 0x01;
    const FLAG_FRONT_CCW: u8 = 0x02;
    const FLAG_FORCE_OPAQUE: u8 = 0x04;
    const FLAG_FORCE_NON_OPAQUE: u8 = 0x08;

    const RAY_FLAG_CULL_BACK: u32 = 0x10;
    const RAY_FLAG_CULL_FRONT: u32 = 0x20;

    let instances = [
        // Inst 0: x=10, 2x scale -> covers x in [10,14], y in [0,4], mask 0x01, Hg0, FORCE_OPAQUE.
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 10.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x01,
            0x01,
            0,
            FLAG_FORCE_OPAQUE,
        ),
        // Inst 1: x=20, 90-deg Z rotation + 2x scale -> covers x in [16,20], y in [0,4], mask 0x02, Hg1.
        pack_tlas_instance(
            [
                [0.0, -2.0, 0.0, 20.0],
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x02,
            0x02,
            1,
            FLAG_FORCE_OPAQUE,
        ),
        // Inst 2: x=30, 2x scale, mask 0x04, Hg2, FORCE_NON_OPAQUE (AnyHit MUST execute).
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 30.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x03,
            0x04,
            2,
            FLAG_FORCE_NON_OPAQUE,
        ),
        // Inst 3: x=40, 2x scale, mask 0x04, Hg2, FORCE_OPAQUE (AnyHit MUST be skipped).
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 40.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x04,
            0x04,
            2,
            FLAG_FORCE_OPAQUE,
        ),
        // Inst 4: x=50, 2x scale, mask 0x08, Hg0, CULL_DISABLE | FORCE_OPAQUE.
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 50.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x05,
            0x08,
            0,
            FLAG_CULL_DISABLE | FLAG_FORCE_OPAQUE,
        ),
        // Inst 5: x=60, 2x scale, mask 0x08, Hg1, FRONT_CCW | FORCE_OPAQUE.
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 60.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x06,
            0x08,
            1,
            FLAG_FRONT_CCW | FLAG_FORCE_OPAQUE,
        ),
        // Inst 6: x=70, 2x scale, mask 0x08, Hg1, default winding + FORCE_OPAQUE (reference vs Inst 5).
        pack_tlas_instance(
            [
                [2.0, 0.0, 0.0, 70.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            0x07,
            0x08,
            1,
            FLAG_FORCE_OPAQUE,
        ),
    ];
    let mut inst_bytes = Vec::with_capacity(instances.len() * 64);
    for inst in &instances {
        inst_bytes.extend_from_slice(inst);
    }

    // 14 test rays: (ox, oy, ray_flags, cull_mask).
    let test_rays: [(f32, f32, u32, u32); 14] = [
        (13.0, 0.5, 0, 0x01),                  // 0: Inst 0 hit (2x scale) -> 0x1100_0001
        (15.0, 0.5, 0, 0x01),                  // 1: Inst 0 outside scaled triangle -> MISS
        (13.0, 0.5, 0, 0x02),                  // 2: Inst 0 masked out -> MISS
        (19.0, 1.0, 0, 0x02),                  // 3: Inst 1 hit (90-deg Z rot) -> 0x2200_0002
        (21.0, 1.0, 0, 0x02),                  // 4: Inst 1 unrotated spot -> MISS
        (19.0, 1.0, 0, 0x01),                  // 5: Inst 1 masked out -> MISS
        (30.5, 0.5, 0, 0x04),                  // 6: Inst 2 FORCE_NON_OPAQUE -> 0x3380_0003
        (40.5, 0.5, 0, 0x04),                  // 7: Inst 3 FORCE_OPAQUE -> 0x3300_0004
        (50.5, 0.5, RAY_FLAG_CULL_BACK, 0x08), // 8: Inst 4 CULL_DISABLE cull_back -> 0x1100_0005
        (50.5, 0.5, RAY_FLAG_CULL_FRONT, 0x08), // 9: Inst 4 CULL_DISABLE cull_front -> 0x1100_0005
        (60.5, 0.5, RAY_FLAG_CULL_BACK, 0x08), // 10: Inst 5 FRONT_CCW cull_back
        (60.5, 0.5, RAY_FLAG_CULL_FRONT, 0x08), // 11: Inst 5 FRONT_CCW cull_front
        (70.5, 0.5, RAY_FLAG_CULL_BACK, 0x08), // 12: Inst 6 default cull_back
        (70.5, 0.5, RAY_FLAG_CULL_FRONT, 0x08), // 13: Inst 6 default cull_front
    ];
    let mut ray_bytes = Vec::with_capacity(test_rays.len() * 16);
    for &(ox, oy, fl, mk) in &test_rays {
        ray_bytes.extend_from_slice(&ox.to_le_bytes());
        ray_bytes.extend_from_slice(&oy.to_le_bytes());
        ray_bytes.extend_from_slice(&fl.to_le_bytes());
        ray_bytes.extend_from_slice(&mk.to_le_bytes());
    }

    let tri_spec = D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 81_001,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: false,
    };
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, std::slice::from_ref(&tri_spec), 0)
        .expect("BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], instances.len() as u32)
        .expect("TLAS prebuild");

    const BUF_VB: u64 = 81_001;
    const BUF_BLAS: u64 = 81_002;
    const BUF_TLAS: u64 = 81_003;
    const BUF_SCRATCH: u64 = 81_004;
    const BUF_INST: u64 = 81_005;
    const BUF_SBT: u64 = 81_006;
    const BUF_RAYS: u64 = 81_007;
    const BUF_OUT: u64 = 81_008;

    let out_bytes_len = test_rays.len() * 4;
    let scratch_len = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(4096);

    let resources = vec![
        buf_spec(BUF_VB, vert_bytes.len() as u64, true, false),
        buf_spec(
            BUF_BLAS,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            BUF_TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(BUF_SCRATCH, scratch_len, false, false),
        buf_spec(BUF_INST, inst_bytes.len() as u64, true, false),
        buf_spec(BUF_SBT, sbt_bytes.len() as u64, true, false),
        buf_spec(BUF_RAYS, ray_bytes.len() as u64, true, false),
        buf_spec(BUF_OUT, out_bytes_len as u64, false, true),
    ];

    let blas_targets = vec![(BUF_BLAS, 0); instances.len()];
    let commands = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: BUF_BLAS,
            dst_offset: 0,
            scratch_res_id: BUF_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(vec![tri_spec]),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: BUF_TLAS,
            dst_offset: 0,
            scratch_res_id: BUF_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: BUF_INST,
                instance_buf_offset: 0,
                instance_count: instances.len() as u32,
                instance_blas_targets: blas_targets,
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: RT_PSO_ID,
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: BUF_SBT,
                offset: sbt_layout.raygen.offset,
                size: sbt_layout.raygen.size,
                stride: sbt_layout.raygen.stride,
            },
            miss: D3d12ExecRtDispatchTableRegion {
                res_id: BUF_SBT,
                offset: sbt_layout.miss.offset,
                size: sbt_layout.miss.size,
                stride: sbt_layout.miss.stride,
            },
            hit_group: D3d12ExecRtDispatchTableRegion {
                res_id: BUF_SBT,
                offset: sbt_layout.hit_group.offset,
                size: sbt_layout.hit_group.size,
                stride: sbt_layout.hit_group.stride,
            },
            callable: D3d12ExecRtDispatchTableRegion::default(),
            width: test_rays.len() as u32,
            height: 1,
            depth: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 11,
                    stages: SHADER_STAGE_ALL_RT_KHR,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: BUF_TLAS,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 2,
                    stages: SHADER_STAGE_ALL_RT_KHR,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_RAYS,
                        offset: 0,
                        size: ray_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 2,
                    kind: 4,
                    stages: SHADER_STAGE_ALL_RT_KHR,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_OUT,
                        offset: 0,
                        size: out_bytes_len as u64,
                    },
                },
            ],
        },
    ];

    let result = env
        .exec
        .execute_batch(
            &resources,
            &[
                (BUF_VB, &vert_bytes),
                (BUF_INST, &inst_bytes),
                (BUF_SBT, &sbt_bytes),
                (BUF_RAYS, &ray_bytes),
            ],
            &[(BUF_OUT, out_bytes_len)],
            &[],
            &[],
            &commands,
            None,
        )
        .expect("entry472 DXR TLAS batch failed");

    let out_bytes = find_readback(&result, BUF_OUT);
    let got: Vec<u32> = out_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    assert_eq!(got[0], 0x1100_0001, "ray 0: Inst 0 scale+mask+Hg0");
    assert_eq!(got[1], MISS_TAG, "ray 1: Inst 0 outside scaled triangle");
    assert_eq!(got[2], MISS_TAG, "ray 2: Inst 0 masked out");
    assert_eq!(got[3], 0x2200_0002, "ray 3: Inst 1 90-deg Z rot+mask+Hg1");
    assert_eq!(got[4], MISS_TAG, "ray 4: Inst 1 unrotated spot misses");
    assert_eq!(got[5], MISS_TAG, "ray 5: Inst 1 masked out");
    assert_eq!(
        got[6], 0x3380_0003,
        "ray 6: Inst 2 FORCE_NON_OPAQUE runs AnyHit"
    );
    assert_eq!(
        got[7], 0x3300_0004,
        "ray 7: Inst 3 FORCE_OPAQUE skips AnyHit"
    );
    assert_eq!(
        got[8], 0x1100_0005,
        "ray 8: Inst 4 CULL_DISABLE cull_back hits"
    );
    assert_eq!(
        got[9], 0x1100_0005,
        "ray 9: Inst 4 CULL_DISABLE cull_front hits"
    );

    // Inst 5 (FRONT_CCW) vs Inst 6 (default winding): cull_back and cull_front MUST invert.
    let i5_cb = got[10] == 0x2200_0006;
    let i5_cf = got[11] == 0x2200_0006;
    let i6_cb = got[12] == 0x2200_0007;
    let i6_cf = got[13] == 0x2200_0007;
    assert!(
        i5_cb ^ i5_cf,
        "Inst 5 FRONT_CCW must hit exactly one face: {got:?}"
    );
    assert!(
        i6_cb ^ i6_cf,
        "Inst 6 default must hit exactly one face: {got:?}"
    );
    assert_ne!(
        i5_cb, i6_cb,
        "Inst 5 FRONT_CCW and Inst 6 default must flip front/back culling: {got:?}"
    );
    assert_ne!(
        i5_cf, i6_cf,
        "Inst 5 FRONT_CCW and Inst 6 default must flip front/back culling: {got:?}"
    );

    eprintln!("[entry472::dxr_tlas] PASS rays={got:08x?}");
}
