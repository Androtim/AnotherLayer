//! Entry #531: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. 4x MSAA render + depth + `SV_SampleIndex` / `SV_Coverage` sample-rate shading in `ps_6_6`,
//!    diagonal geometric edge coverage, and `ResolveSubresource` (`vkCmdResolveImage`), checking
//!    exact interior RGB, exact partial-coverage blends (1/4, 2/4, 3/4, and 4/4 per-sample mix)
//!    within +-2 UNORM, and zero leaks on teardown.
//! 2. Multi-mip `Texture2DArray` (4 slices x 4 mips), `TextureCube` (6 faces x 3 mips), and
//!    `Texture3D` (`16x16x8`, 3 mips) uploads via `CopyBufferToTexture` (both packed multi-slice
//!    and per-slice `dst_z` offsets), cross-slice/cross-image/3D sub-region copies via
//!    `CopyTextureToTextureRegion`, and verification in both `cs_6_6` and `ps_6_6` across every
//!    mip, slice, face, depth slice, and copied/untouched region within +-1 UNORM, plus zero
//!    leaks on teardown.
//! 3. 64 distinct `Texture2D` SRVs in a bindless descriptor array indexed dynamically via
//!    `NonUniformResourceIndex` in both `cs_6_6` and `ps_6_6`, rotating permutations across
//!    12 frames with mid-run destruction and recreation of 16 textures per churn cycle (frames
//!    3, 6, and 9) to stress deferred descriptor retirement and standby slab recycling, checking
//!    all 64 outputs every frame, 0 bytes VRAM growth on RTX 4060 Ti, and zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::GraphicsDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_RESOURCE_DIM_TEX2D: u32 = 3;
const D3D12_RESOURCE_DIM_TEX3D: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry531")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry531_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf, String, bool)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry531 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let adapter_name = info.device_name.clone();
    let is_software = adapter_name.to_ascii_lowercase().contains("llvmpipe");
    eprintln!(
        "[entry531] {label}: adapter=`{adapter_name}` vendor=0x{:04x} device=0x{:04x} software={is_software}",
        info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir, adapter_name, is_software))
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

fn convert_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(offset),
        })
        .collect()
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

const fn align_up(value: u32, align: u32) -> u32 {
    let a = if align == 0 { 1 } else { align };
    value.div_ceil(a) * a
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

#[allow(clippy::too_many_arguments)]
fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    sample_count: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_CMP_ALWAYS,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: i32, ctx: &str) {
    for c in 0..4 {
        let diff = (i32::from(actual[c]) - i32::from(expected[c])).abs();
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn pack_cb_u32x4(words: [u32; 4]) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    for (i, &w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn pack_solid_rgba_slice(
    dst: &mut Vec<u8>,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
    rgba: [u8; 4],
) -> u64 {
    let off = dst.len() as u64;
    let slice_bytes = (row_pitch * height) as usize;
    let total = slice_bytes * depth as usize;
    let base = dst.len();
    dst.resize(base + total, 0);
    for z in 0..depth as usize {
        for y in 0..height as usize {
            let row = base + z * slice_bytes + y * row_pitch as usize;
            for x in 0..width as usize {
                let px = row + x * 4;
                dst[px..px + 4].copy_from_slice(&rgba);
            }
        }
    }
    off
}

fn assert_clean_teardown(exec: &D3d12VkExecutor, label: &str) {
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked_allocated_bytes must be 0"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active_slab_count must be 0"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes must be 0"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys must be 0"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires must be 0"
    );
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba_pixel(data: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [data[off], data[off + 1], data[off + 2], data[off + 3]]
}

// ---------------------------------------------------------------------------
// Test 1: MSAA 4x Resolve + SV_SampleIndex / SV_Coverage + Diagonal Edge
// ---------------------------------------------------------------------------

#[test]
fn entry531_msaa4x_resolve_and_sample_coverage_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, adapter, _is_sw)) = open_executor("msaa4x_resolve_cov") else {
        return;
    };
    assert!(
        exec.vulkan_device().supports_sample_rate_shading(),
        "{adapter}: expected sample_rate_shading support for SV_SampleIndex test"
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4; // already 256-byte aligned
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    const MSAA_COLOR_ID: u64 = 101;
    const MSAA_DEPTH_ID: u64 = 102;
    const RESOLVE_ID: u64 = 103;
    const RB_ID: u64 = 104;
    const CB_SOLID_BG_ID: u64 = 105;
    const CB_SOLID_MID_ID: u64 = 106;
    const CB_SOLID_FAR_ID: u64 = 107;
    const CB_DIAG_ID: u64 = 108;

    const PSO_SOLID: u64 = 1;
    const PSO_DIAG: u64 = 2;
    const PSO_SAMPLE_COV: u64 = 3;

    let solid_vs = r#"
cbuffer Params : register(b0) {
    float4 gColor;
    float4 gDepthRect; // x = depth, y = mode (0=fullscreen, 1=upper-right diag)
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float z = gDepthRect.x;
    if (gDepthRect.y < 0.5) {
        float2 uv = float2((vid << 1) & 2, vid & 2);
        o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), z, 1.0);
    } else {
        // Right triangle spanning x in [32, 64], y in [0, 32] in a 64x64 viewport.
        // NDC: x=32 -> 0.0, x=64 -> 1.0; y=0 -> 1.0, y=32 -> 0.0.
        float2 p = float2(0.0, 1.0);
        if (vid == 1u) p = float2(1.0, 1.0);
        else if (vid == 2u) p = float2(0.0, 0.0);
        o.pos = float4(p.x, p.y, z, 1.0);
    }
    o.col = gColor;
    return o;
}
"#;
    let solid_ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let sample_cov_ps = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
};
PsOut main(float4 pos : SV_Position, uint sid : SV_SampleIndex, uint cov_in : SV_Coverage) {
    PsOut o;
    int ix = int(floor(pos.x));
    if (ix < 16) {
        // Exactly 1/4 sample covered -> (64, 0, 0, 255) over black
        o.cov = cov_in & 0x1u;
        o.col = float4(1.0, 0.0, 0.0, 1.0);
    } else if (ix < 32) {
        // Exactly 2/4 samples covered -> (0, 128, 0, 255) over black
        o.cov = cov_in & 0x5u;
        o.col = float4(0.0, 1.0, 0.0, 1.0);
    } else if (ix < 48) {
        // Exactly 3/4 samples covered -> (0, 0, 191, 255) over black
        o.cov = cov_in & 0x7u;
        o.col = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        // All 4/4 samples shaded uniquely via SV_SampleIndex:
        // s0=(1,0,0), s1=(0,1,0), s2=(0,0,1), s3=(1,1,0) -> avg=(0.5, 0.5, 0.25, 1.0)
        o.cov = cov_in & 0xFu;
        if (sid == 0u) o.col = float4(1.0, 0.0, 0.0, 1.0);
        else if (sid == 1u) o.col = float4(0.0, 1.0, 0.0, 1.0);
        else if (sid == 2u) o.col = float4(0.0, 0.0, 1.0, 1.0);
        else o.col = float4(1.0, 1.0, 0.0, 1.0);
    }
    return o;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e531_msaa_vs", solid_vs, "main", "vs_6_6", 0);
    let (fs_spv, _) = compile_hlsl_opt("e531_full_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (solid_ps_spv, _) = compile_hlsl_opt(
        "e531_msaa_solid_ps",
        solid_ps,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cov_ps_spv, _) = compile_hlsl_opt(
        "e531_msaa_cov_ps",
        sample_cov_ps,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_vs_cb = find_binding(&vs_b, 0, 0);

    let res_specs = vec![
        tex_spec(
            MSAA_COLOR_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            W,
            H,
            1,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(
            MSAA_DEPTH_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            W,
            H,
            1,
            1,
            4,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        tex_spec(
            RESOLVE_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            W,
            H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(RB_ID, RB_BYTES, false, true),
        buf_spec(CB_SOLID_BG_ID, 256, true, false),
        buf_spec(CB_SOLID_MID_ID, 256, true, false),
        buf_spec(CB_SOLID_FAR_ID, 256, true, false),
        buf_spec(CB_DIAG_ID, 256, true, false),
    ];

    let gfx_psos = vec![
        base_gfx_pso(
            PSO_SOLID,
            vs_spv.clone(),
            solid_ps_spv.clone(),
            vs_b.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            4,
            true,
            true,
            D3D12_CMP_LESS,
        ),
        base_gfx_pso(
            PSO_DIAG,
            vs_spv,
            solid_ps_spv,
            vs_b,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            4,
            true,
            true,
            D3D12_CMP_LESS,
        ),
        base_gfx_pso(
            PSO_SAMPLE_COV,
            fs_spv,
            cov_ps_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            4,
            true,
            true,
            D3D12_CMP_ALWAYS,
        ),
    ];

    let pack_cb = |rgba: [f32; 4], depth: f32, mode: f32| -> Vec<u8> {
        let mut out = vec![0u8; 256];
        let vals = [rgba[0], rgba[1], rgba[2], rgba[3], depth, mode, 0.0, 0.0];
        for (i, &v) in vals.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    };

    let uploads = [
        // Upper-left background green at z = 0.6
        (CB_SOLID_BG_ID, pack_cb([0.0, 1.0, 0.0, 1.0], 0.6, 0.0)),
        // Upper-left closer blue at z = 0.3 (wins depth test)
        (CB_SOLID_MID_ID, pack_cb([0.0, 0.0, 1.0, 1.0], 0.3, 0.0)),
        // Upper-left farther magenta at z = 0.9 (rejected by depth test)
        (CB_SOLID_FAR_ID, pack_cb([1.0, 0.0, 1.0, 1.0], 0.9, 0.0)),
        // Upper-right diagonal cyan triangle at z = 0.4
        (CB_DIAG_ID, pack_cb([0.0, 1.0, 1.0, 1.0], 0.4, 1.0)),
    ];

    let rtv = D3d12ExecRenderTarget {
        resource_id: MSAA_COLOR_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = D3d12ExecRenderTarget {
        resource_id: MSAA_DEPTH_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let cb_slot = |id: u64| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_vs_cb,
            kind: 0,
            stages: SHADER_STAGE_ALL_GFX,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: id,
                offset: 0,
                size: 256,
            },
        }]
    };

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: MSAA_COLOR_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: MSAA_DEPTH_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        // Pass 1: Solid interior depth-test stack + diagonal triangle in upper half.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rtv],
            dsv: Some(dsv),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        // Upper-left [0..16, 0..32]: solid green (z=0.6) kept visible
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOLID,
            bindings: cb_slot(CB_SOLID_BG_ID),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Upper-left-mid [16..32, 0..32]: green (z=0.6) overwritten by blue (z=0.3), magenta (z=0.9) rejected
        D3d12ExecCommand::SetScissors(vec![[16, 0, 32, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOLID,
            bindings: cb_slot(CB_SOLID_BG_ID),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOLID,
            bindings: cb_slot(CB_SOLID_MID_ID),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOLID,
            bindings: cb_slot(CB_SOLID_FAR_ID),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Upper-right [32..64, 0..32]: diagonal cyan triangle over black background
        D3d12ExecCommand::SetScissors(vec![[32, 0, 64, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DIAG,
            bindings: cb_slot(CB_DIAG_ID),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Sample-rate SV_SampleIndex + SV_Coverage output bands in lower half [0..64, 32..64]
        D3d12ExecCommand::SetScissors(vec![[0, 32, 64, 64]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE_COV,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Resolve 4x MSAA -> 1x resolve target and copy to readback
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RESOLVE_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: MSAA_COLOR_ID,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: RESOLVE_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    exec.set_graphics_pso_ext(
        PSO_SAMPLE_COV,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );
    let upload_refs: Vec<(u64, &[u8])> = uploads
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let out = exec
        .execute_batch(
            &res_specs,
            &upload_refs,
            &[(RB_ID, RB_BYTES as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry531 msaa4x execute_batch");
    let pixels = find_readback(&out.readback_buffers, RB_ID);

    // 1. Interior solid colors + depth test rejection
    assert_rgba_near(
        read_rgba_pixel(pixels, ROW_PITCH, 8, 16),
        [0, 255, 0, 255],
        1,
        "interior green",
    );
    assert_rgba_near(
        read_rgba_pixel(pixels, ROW_PITCH, 24, 16),
        [0, 0, 255, 255],
        1,
        "interior depth-winner blue (far magenta rejected)",
    );

    // 2. Geometric diagonal triangle [32..64, 0..32]
    assert_rgba_near(
        read_rgba_pixel(pixels, ROW_PITCH, 34, 2),
        [0, 255, 255, 255],
        1,
        "diagonal interior cyan",
    );
    assert_rgba_near(
        read_rgba_pixel(pixels, ROW_PITCH, 61, 29),
        [0, 0, 0, 255],
        1,
        "diagonal exterior black",
    );
    let mut diag_partial_count = 0usize;
    let mut diag_sample_vals = Vec::new();
    for y in 0..32u32 {
        for x in 32..64u32 {
            let px = read_rgba_pixel(pixels, ROW_PITCH, x, y);
            assert_eq!(px[0], 0, "diagonal edge red must stay 0 at ({x},{y})");
            let g_diff = (i32::from(px[1]) - i32::from(px[2])).abs();
            assert!(
                g_diff <= 1,
                "diagonal edge G/B must match for cyan at ({x},{y}): {px:?}"
            );
            if px[1] > 0 && px[1] < 255 {
                diag_partial_count += 1;
                diag_sample_vals.push((x, y, px[1]));
                let nearest_quarter = [64i32, 128, 191]
                    .into_iter()
                    .map(|q| (i32::from(px[1]) - q).abs())
                    .min()
                    .unwrap();
                assert!(
                    nearest_quarter <= 2,
                    "diagonal partial pixel ({x},{y})={px:?} must land on 1/4, 2/4, or 3/4 resolve step"
                );
            }
        }
    }
    assert!(
        diag_partial_count >= 16,
        "expected anti-aliased diagonal edge pixels on 4x MSAA, got {diag_partial_count}"
    );

    // 3. Exact SV_Coverage & SV_SampleIndex bands in lower half (y in 32..64)
    let p_1q = read_rgba_pixel(pixels, ROW_PITCH, 8, 48);
    let p_2q = read_rgba_pixel(pixels, ROW_PITCH, 24, 48);
    let p_3q = read_rgba_pixel(pixels, ROW_PITCH, 40, 48);
    let p_si = read_rgba_pixel(pixels, ROW_PITCH, 56, 48);
    eprintln!(
        "[entry531] {adapter} msaa4x: diag_partial={diag_partial_count} sample={:?} cov1/4={p_1q:?} cov2/4={p_2q:?} cov3/4={p_3q:?} sample_idx={p_si:?}",
        diag_sample_vals.iter().take(4).collect::<Vec<_>>()
    );
    assert_rgba_near(p_1q, [64, 0, 0, 255], 2, "SV_Coverage 1/4 red");
    assert_rgba_near(p_2q, [0, 128, 0, 255], 2, "SV_Coverage 2/4 green");
    assert_rgba_near(p_3q, [0, 0, 191, 255], 2, "SV_Coverage 3/4 blue");
    assert_rgba_near(p_si, [128, 128, 64, 255], 2, "SV_SampleIndex 4/4 mix");

    // Check across full interior of each band to ensure no row/tile glitch
    for y in [34u32, 48, 62] {
        assert_rgba_near(
            read_rgba_pixel(pixels, ROW_PITCH, 4, y),
            [64, 0, 0, 255],
            2,
            "cov 1/4 sweep",
        );
        assert_rgba_near(
            read_rgba_pixel(pixels, ROW_PITCH, 20, y),
            [0, 128, 0, 255],
            2,
            "cov 2/4 sweep",
        );
        assert_rgba_near(
            read_rgba_pixel(pixels, ROW_PITCH, 36, y),
            [0, 0, 191, 255],
            2,
            "cov 3/4 sweep",
        );
        assert_rgba_near(
            read_rgba_pixel(pixels, ROW_PITCH, 52, y),
            [128, 128, 64, 255],
            2,
            "sample_idx sweep",
        );
    }

    let all_ids = [
        MSAA_COLOR_ID,
        MSAA_DEPTH_ID,
        RESOLVE_ID,
        RB_ID,
        CB_SOLID_BG_ID,
        CB_SOLID_MID_ID,
        CB_SOLID_FAR_ID,
        CB_DIAG_ID,
    ];
    for rid in all_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&all_ids);
    assert_clean_teardown(&exec, "entry531_msaa4x");

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry531] PASS msaa4x resolve + sample coverage on {adapter}");
}

// ---------------------------------------------------------------------------
// Test 2: Mip-chain Texture2DArray, TextureCube, Texture3D + Sub-region Copies
// ---------------------------------------------------------------------------

#[test]
fn entry531_mip_chain_2d_array_cube_3d_subresource_copies_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, adapter, _is_sw)) = open_executor("mip_array_cube_3d") else {
        return;
    };

    const TEX_2DA_ID: u64 = 201;
    const TEX_CUBE_ID: u64 = 202;
    const TEX_3D_ID: u64 = 203;
    const TEX_2D_SRC_ID: u64 = 204;
    const UPLOAD_ID: u64 = 205;
    const OUT_CS_ID: u64 = 206;
    const RT_PS_ID: u64 = 207;
    const RB_CS_ID: u64 = 208;
    const RB_PS_ID: u64 = 209;

    const PSO_CS: u64 = 10;
    const PSO_PS: u64 = 11;

    // Marker layout:
    //   0..16  : Texture2DArray 4 slices x 4 mips (idx = slice * 4 + mip)
    //   16..34 : TextureCube    6 faces  x 3 mips (idx = face * 3 + mip)
    //   34..48 : Texture3D      16x16x8, 3 mips: mip0(8) + mip1(4) + mip2(2) = 14 slices
    //   48..53 : CopyTextureToTextureRegion destinations:
    //            48 = 2DArray same-image copy (mip1, slice2 [2..4,2..4] -> mip1, slice0 [4..6,4..6])
    //            49 = 2DArray cross-image copy (TEX_2D_SRC -> mip0, slice3 [8..12,8..12])
    //            50 = Cube same-image copy (mip1, face4 [0..2,0..2] -> mip1, face1 [2..4,2..4])
    //            51 = 3D same-image copy z=0 (mip1 [0..2,0..2,2] -> mip1 [4..6,4..6,0])
    //            52 = 3D same-image copy z=1 (mip1 [0..2,0..2,3] -> mip1 [4..6,4..6,1])
    //   53..57 : Untouched neighbor verification for copied destinations (no bleed/offset error)
    //            53 = 2DArray (mip1, slice0) at [1,1]
    //            54 = 2DArray (mip0, slice3) at [2,2]
    //            55 = Cube    (mip1, face1)  at uv=(0.25, 0.25)
    //            56 = 3D      (mip1, z=0)    at [1,1,0]
    const TOTAL_SLOTS: usize = 57;
    const OUT_CS_BYTES: u64 = (TOTAL_SLOTS * 4) as u64;
    const RT_PS_PITCH: u32 = align_up(TOTAL_SLOTS as u32 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const RB_PS_BYTES: u64 = RT_PS_PITCH as u64;

    let marker_2da = |slice: u32, mip: u32| -> [u8; 4] {
        [
            (17 + slice * 53) as u8,
            (31 + mip * 61) as u8,
            (slice * 37 + mip * 19 + 41) as u8,
            255,
        ]
    };
    let marker_cube = |face: u32, mip: u32| -> [u8; 4] {
        [
            (97 + face * 29) as u8,
            (13 + mip * 79) as u8,
            (face * 43 + mip * 23 + 11) as u8,
            255,
        ]
    };
    let marker_3d = |mip: u32, z: u32| -> [u8; 4] {
        [
            (211 - mip * 59) as u8,
            (47 + z * 27) as u8,
            (mip * 71 + z * 17 + 7) as u8,
            255,
        ]
    };
    let marker_2d_src = [244u8, 12u8, 189u8, 255u8];

    let mut upload = Vec::<u8>::new();
    let mut copy_cmds = Vec::<D3d12ExecCommand>::new();

    // 1. Upload Texture2DArray (16x16, 4 slices, 4 mips)
    for slice in 0..4u32 {
        for mip in 0..4u32 {
            let mw = (16u32 >> mip).max(1);
            let mh = (16u32 >> mip).max(1);
            let rp = align_up(mw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let off = pack_solid_rgba_slice(&mut upload, mw, mh, 1, rp, marker_2da(slice, mip));
            copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_2DA_ID,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UPLOAD_ID,
                src_offset: off,
                row_pitch: rp,
                width: mw,
                height: mh,
                depth: 1,
            });
        }
    }

    // 2. Upload TextureCube (8x8, 6 faces, 3 mips)
    for face in 0..6u32 {
        for mip in 0..3u32 {
            let mw = (8u32 >> mip).max(1);
            let mh = (8u32 >> mip).max(1);
            let rp = align_up(mw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let off = pack_solid_rgba_slice(&mut upload, mw, mh, 1, rp, marker_cube(face, mip));
            copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_CUBE_ID,
                dst_mip: mip,
                dst_array_slice: face,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UPLOAD_ID,
                src_offset: off,
                row_pitch: rp,
                width: mw,
                height: mh,
                depth: 1,
            });
        }
    }

    // 3. Upload Texture3D (16x16x8, 3 mips):
    //    mip 0: packed 8-slice single CopyBufferToTexture (tests buffer_image_height)
    //    mip 1 & mip 2: per-z-slice CopyBufferToTexture with dst_z (tests image_offset.z)
    {
        let rp0 = align_up(16 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let base_off = upload.len() as u64;
        for z in 0..8u32 {
            let _ = pack_solid_rgba_slice(&mut upload, 16, 16, 1, rp0, marker_3d(0, z));
        }
        copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_3D_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_ID,
            src_offset: base_off,
            row_pitch: rp0,
            width: 16,
            height: 16,
            depth: 8,
        });
    }
    for mip in 1..3u32 {
        let mw = (16u32 >> mip).max(1);
        let mh = (16u32 >> mip).max(1);
        let md = (8u32 >> mip).max(1);
        let rp = align_up(mw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        for z in 0..md {
            let off = pack_solid_rgba_slice(&mut upload, mw, mh, 1, rp, marker_3d(mip, z));
            copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_3D_ID,
                dst_mip: mip,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: z,
                src_buf_id: UPLOAD_ID,
                src_offset: off,
                row_pitch: rp,
                width: mw,
                height: mh,
                depth: 1,
            });
        }
    }

    // 4. Upload 4x4 2D source marker texture for cross-image CopyTextureToTextureRegion
    {
        let rp = align_up(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let off = pack_solid_rgba_slice(&mut upload, 4, 4, 1, rp, marker_2d_src);
        copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_2D_SRC_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_ID,
            src_offset: off,
            row_pitch: rp,
            width: 4,
            height: 4,
            depth: 1,
        });
    }

    // 5. Sub-region copies via CopyTextureToTextureRegion
    // (a) Texture2DArray same-image cross-slice copy: (mip1, slice2) -> (mip1, slice0 [4..6,4..6])
    copy_cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
        dst_id: TEX_2DA_ID,
        dst_mip: 1,
        dst_array_slice: 0,
        dst_offset: [4, 4, 0],
        src_id: TEX_2DA_ID,
        src_mip: 1,
        src_array_slice: 2,
        src_offset: [2, 2, 0],
        extent: [2, 2, 1],
    });
    // (b) Cross-image copy: Texture2D -> Texture2DArray (mip0, slice3 [8..12,8..12])
    copy_cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
        dst_id: TEX_2DA_ID,
        dst_mip: 0,
        dst_array_slice: 3,
        dst_offset: [8, 8, 0],
        src_id: TEX_2D_SRC_ID,
        src_mip: 0,
        src_array_slice: 0,
        src_offset: [0, 0, 0],
        extent: [4, 4, 1],
    });
    // (c) TextureCube same-image cross-face copy: (mip1, face4) -> (mip1, face1 [2..4,2..4])
    copy_cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
        dst_id: TEX_CUBE_ID,
        dst_mip: 1,
        dst_array_slice: 1,
        dst_offset: [2, 2, 0],
        src_id: TEX_CUBE_ID,
        src_mip: 1,
        src_array_slice: 4,
        src_offset: [0, 0, 0],
        extent: [2, 2, 1],
    });
    // (d) Texture3D same-image cross-z-slice copy: (mip1 [0..2,0..2,2..4]) -> (mip1 [4..6,4..6,0..2])
    copy_cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
        dst_id: TEX_3D_ID,
        dst_mip: 1,
        dst_array_slice: 0,
        dst_offset: [4, 4, 0],
        src_id: TEX_3D_ID,
        src_mip: 1,
        src_array_slice: 0,
        src_offset: [0, 0, 2],
        extent: [2, 2, 2],
    });

    let sample_fn = r#"
float4 eval_sample(uint idx) {
    if (idx < 16u) {
        uint slice = idx / 4u;
        uint mip = idx % 4u;
        return gT2DA.SampleLevel(gSmp, float3(0.1875, 0.1875, (float)slice), (float)mip);
    }
    if (idx < 34u) {
        uint ci = idx - 16u;
        uint face = ci / 3u;
        uint mip = ci % 3u;
        float3 dir = float3(1.0, 0.5, 0.5);
        if (face == 0u) dir = float3(1.0, 0.5, 0.5);
        else if (face == 1u) dir = float3(-1.0, 0.5, -0.5);
        else if (face == 2u) dir = float3(-0.5, 1.0, -0.5);
        else if (face == 3u) dir = float3(-0.5, -1.0, 0.5);
        else if (face == 4u) dir = float3(-0.5, 0.5, 1.0);
        else dir = float3(0.5, 0.5, -1.0);
        return gCube.SampleLevel(gSmp, dir, (float)mip);
    }
    if (idx < 48u) {
        uint ti = idx - 34u;
        if (ti < 8u) {
            return gT3D.SampleLevel(gSmp, float3(0.1875, 0.1875, ((float)ti + 0.5) / 8.0), 0.0);
        } else if (ti < 12u) {
            uint z = ti - 8u;
            return gT3D.SampleLevel(gSmp, float3(0.1875, 0.1875, ((float)z + 0.5) / 4.0), 1.0);
        } else {
            uint z = ti - 12u;
            return gT3D.SampleLevel(gSmp, float3(0.25, 0.25, ((float)z + 0.5) / 2.0), 2.0);
        }
    }
    // Copied sub-region results
    if (idx == 48u) return gT2DA.SampleLevel(gSmp, float3(5.5 / 8.0, 5.5 / 8.0, 0.0), 1.0);
    if (idx == 49u) return gT2DA.SampleLevel(gSmp, float3(10.5 / 16.0, 10.5 / 16.0, 3.0), 0.0);
    if (idx == 50u) return gCube.SampleLevel(gSmp, float3(-1.0, -0.5, 0.5), 1.0);
    if (idx == 51u) return gT3D.SampleLevel(gSmp, float3(5.5 / 8.0, 5.5 / 8.0, 0.5 / 4.0), 1.0);
    if (idx == 52u) return gT3D.SampleLevel(gSmp, float3(5.5 / 8.0, 5.5 / 8.0, 1.5 / 4.0), 1.0);
    // Untouched neighboring texels in copy-target subresources
    if (idx == 53u) return gT2DA.SampleLevel(gSmp, float3(1.5 / 8.0, 1.5 / 8.0, 0.0), 1.0);
    if (idx == 54u) return gT2DA.SampleLevel(gSmp, float3(2.5 / 16.0, 2.5 / 16.0, 3.0), 0.0);
    if (idx == 55u) return gCube.SampleLevel(gSmp, float3(-1.0, 0.5, -0.5), 1.0);
    return gT3D.SampleLevel(gSmp, float3(1.5 / 8.0, 1.5 / 8.0, 0.5 / 4.0), 1.0);
}
"#;

    let cs_hlsl = format!(
        "Texture2DArray<float4> gT2DA : register(t0);\n\
         TextureCube<float4> gCube : register(t1);\n\
         Texture3D<float4> gT3D : register(t2);\n\
         SamplerState gSmp : register(s0);\n\
         RWStructuredBuffer<uint> gOut : register(u0);\n\
         {sample_fn}\n\
         uint pack_rgba8(float4 c) {{\n\
             uint r = (uint)clamp(c.r * 255.0 + 0.5, 0.0, 255.0);\n\
             uint g = (uint)clamp(c.g * 255.0 + 0.5, 0.0, 255.0);\n\
             uint b = (uint)clamp(c.b * 255.0 + 0.5, 0.0, 255.0);\n\
             uint a = (uint)clamp(c.a * 255.0 + 0.5, 0.0, 255.0);\n\
             return r | (g << 8) | (b << 16) | (a << 24);\n\
         }}\n\
         [numthreads(64, 1, 1)]\n\
         void main(uint3 tid : SV_DispatchThreadID) {{\n\
             if (tid.x < {TOTAL_SLOTS}u) gOut[tid.x] = pack_rgba8(eval_sample(tid.x));\n\
         }}"
    );

    let ps_hlsl = format!(
        "Texture2DArray<float4> gT2DA : register(t0);\n\
         TextureCube<float4> gCube : register(t1);\n\
         Texture3D<float4> gT3D : register(t2);\n\
         SamplerState gSmp : register(s0);\n\
         {sample_fn}\n\
         float4 main(float4 pos : SV_Position) : SV_Target0 {{\n\
             uint idx = min((uint)floor(pos.x), {TOTAL_SLOTS}u - 1u);\n\
             return eval_sample(idx);\n\
         }}"
    );

    let (cs_spv, cs_b) = compile_hlsl_opt("e531_subres_cs", &cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e531_subres_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e531_subres_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let srv_slots = |b: &[D3d12ExecShaderBindingSpec], stages: u32| -> Vec<D3d12ExecBoundSlot> {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(b, 1, 0),
                kind: 1,
                stages,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_2DA_ID,
                    most_detailed_mip: 0,
                    mip_levels: 4,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 4,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(b, 1, 1),
                kind: 1,
                stages,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_CUBE_ID,
                    most_detailed_mip: 0,
                    mip_levels: 3,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 6,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(b, 1, 2),
                kind: 1,
                stages,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_3D_ID,
                    most_detailed_mip: 0,
                    mip_levels: 3,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(b, 3, 0),
                kind: 3,
                stages,
                payload: point_clamp_sampler(),
            },
        ]
    };

    let mut cs_slots = srv_slots(&cs_b, SHADER_STAGE_COMPUTE_BIT);
    cs_slots.push(D3d12ExecBoundSlot {
        spirv_binding: find_binding(&cs_b, 4, 0),
        kind: 4,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: OUT_CS_ID,
            offset: 0,
            size: OUT_CS_BYTES,
        },
    });
    let ps_slots = srv_slots(&ps_b, SHADER_STAGE_FRAGMENT_BIT);

    let res_specs = vec![
        tex_spec(
            TEX_2DA_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            16,
            16,
            4,
            4,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            TEX_CUBE_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            8,
            8,
            6,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            TEX_3D_ID,
            D3D12_RESOURCE_DIM_TEX3D,
            16,
            16,
            8,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            TEX_2D_SRC_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        buf_spec(UPLOAD_ID, upload.len() as u64, true, false),
        buf_spec(OUT_CS_ID, OUT_CS_BYTES, false, false),
        tex_spec(
            RT_PS_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            TOTAL_SLOTS as u32,
            1,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(RB_CS_ID, OUT_CS_BYTES, false, true),
        buf_spec(RB_PS_ID, RB_PS_BYTES, false, true),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let gfx_psos = vec![base_gfx_pso(
        PSO_PS,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        1,
        false,
        false,
        D3D12_CMP_ALWAYS,
    )];

    let mut cmds = copy_cmds;
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_CS,
        bindings: cs_slots,
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_CS_ID,
        dst_offset: 0,
        src_id: OUT_CS_ID,
        src_offset: 0,
        num_bytes: OUT_CS_BYTES,
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: RT_PS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        TOTAL_SLOTS as f32,
        1.0,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        TOTAL_SLOTS as i32,
        1,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_PS,
        bindings: ps_slots,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_PS_ID,
        dst_offset: 0,
        row_pitch: RT_PS_PITCH,
        width: TOTAL_SLOTS as u32,
        height: 1,
        src_tex_id: RT_PS_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let out = exec
        .execute_batch(
            &res_specs,
            &[(UPLOAD_ID, upload.as_slice())],
            &[
                (RB_CS_ID, OUT_CS_BYTES as usize),
                (RB_PS_ID, RB_PS_BYTES as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry531 subresource execute_batch");
    let cs_bytes = find_readback(&out.readback_buffers, RB_CS_ID);
    let ps_bytes = find_readback(&out.readback_buffers, RB_PS_ID);

    let mut expected = Vec::with_capacity(TOTAL_SLOTS);
    for slice in 0..4u32 {
        for mip in 0..4u32 {
            expected.push((format!("2DA[s={slice},m={mip}]"), marker_2da(slice, mip)));
        }
    }
    for face in 0..6u32 {
        for mip in 0..3u32 {
            expected.push((format!("Cube[f={face},m={mip}]"), marker_cube(face, mip)));
        }
    }
    for z in 0..8u32 {
        expected.push((format!("3D[m=0,z={z}]"), marker_3d(0, z)));
    }
    for z in 0..4u32 {
        expected.push((format!("3D[m=1,z={z}]"), marker_3d(1, z)));
    }
    for z in 0..2u32 {
        expected.push((format!("3D[m=2,z={z}]"), marker_3d(2, z)));
    }
    expected.push(("Copy 2DA s2m1->s0m1".to_string(), marker_2da(2, 1)));
    expected.push(("Copy 2D->2DA s3m0".to_string(), marker_2d_src));
    expected.push(("Copy Cube f4m1->f1m1".to_string(), marker_cube(4, 1)));
    expected.push(("Copy 3D m1 z2->z0".to_string(), marker_3d(1, 2)));
    expected.push(("Copy 3D m1 z3->z1".to_string(), marker_3d(1, 3)));
    expected.push(("Untouched 2DA s0m1".to_string(), marker_2da(0, 1)));
    expected.push(("Untouched 2DA s3m0".to_string(), marker_2da(3, 0)));
    expected.push(("Untouched Cube f1m1".to_string(), marker_cube(1, 1)));
    expected.push(("Untouched 3D m1 z0".to_string(), marker_3d(1, 0)));
    assert_eq!(expected.len(), TOTAL_SLOTS);

    for (idx, (label, exp)) in expected.iter().enumerate() {
        let cs_px = [
            cs_bytes[idx * 4],
            cs_bytes[idx * 4 + 1],
            cs_bytes[idx * 4 + 2],
            cs_bytes[idx * 4 + 3],
        ];
        let ps_px = [
            ps_bytes[idx * 4],
            ps_bytes[idx * 4 + 1],
            ps_bytes[idx * 4 + 2],
            ps_bytes[idx * 4 + 3],
        ];
        assert_rgba_near(cs_px, *exp, 1, &format!("cs_6_6 slot {idx} ({label})"));
        assert_rgba_near(ps_px, *exp, 1, &format!("ps_6_6 slot {idx} ({label})"));
    }

    let all_ids = [
        TEX_2DA_ID,
        TEX_CUBE_ID,
        TEX_3D_ID,
        TEX_2D_SRC_ID,
        UPLOAD_ID,
        OUT_CS_ID,
        RT_PS_ID,
        RB_CS_ID,
        RB_PS_ID,
    ];
    for rid in all_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&all_ids);
    assert_clean_teardown(&exec, "entry531_mip_array_cube_3d");

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry531] PASS {TOTAL_SLOTS} subresource checks (2DA 4x4, Cube 6x3, 3D 16x16x8 3-mip, 4 region copies) on {adapter}"
    );
}

// ---------------------------------------------------------------------------
// Test 3: 64 Bindless Textures x 12-Frame Rotation + Mid-Run Churn
// ---------------------------------------------------------------------------

#[test]
fn entry531_bindless_64_textures_12_frame_rotation_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, adapter, is_software)) = open_executor("bindless64_rot12")
    else {
        return;
    };

    const TEX_COUNT: usize = 64;
    const FRAMES: usize = 12;
    const OUT_CS_BYTES: u64 = (TEX_COUNT * 4) as u64;
    const RT_PS_PITCH: u32 = align_up(TEX_COUNT as u32 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const RB_PS_BYTES: u64 = RT_PS_PITCH as u64;
    const TEX_W: u32 = 4;
    const TEX_H: u32 = 4;
    const TEX_RP: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const TEX_BYTES: usize = (TEX_RP * TEX_H) as usize;

    const OUT_CS_ID: u64 = 500;
    const RT_PS_ID: u64 = 501;
    const RB_CS_ID: u64 = 502;
    const RB_PS_ID: u64 = 503;
    const CB_ROT_ID: u64 = 504;
    const UPLOAD_ID: u64 = 505;
    const TEX_ID_BASE: u64 = 1000;

    const PSO_CS: u64 = 20;
    const PSO_PS: u64 = 21;

    let color_for = |slot: usize, gen: u32| -> [u8; 4] {
        [
            ((slot * 3 + gen as usize * 37 + 17) & 0xFF) as u8,
            ((slot * 7 + gen as usize * 53 + 29) & 0xFF) as u8,
            ((slot * 11 + gen as usize * 71 + 43) & 0xFF) as u8,
            255,
        ]
    };

    let cs_hlsl = r#"
cbuffer RotParams : register(b0) {
    uint4 gRot; // x = frame, y = stride (odd coprime with 64), z = shift
};
SamplerState gSmp : register(s0);
RWStructuredBuffer<uint> gOut : register(u0);
uint pack_rgba8(float4 c) {
    uint r = (uint)clamp(c.r * 255.0 + 0.5, 0.0, 255.0);
    uint g = (uint)clamp(c.g * 255.0 + 0.5, 0.0, 255.0);
    uint b = (uint)clamp(c.b * 255.0 + 0.5, 0.0, 255.0);
    uint a = (uint)clamp(c.a * 255.0 + 0.5, 0.0, 255.0);
    return r | (g << 8) | (b << 16) | (a << 24);
}
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x & 63u;
    uint idx = (i * gRot.y + gRot.x * gRot.z) & 63u;
    uint ni = NonUniformResourceIndex(idx);
    Texture2D<float4> tex = ResourceDescriptorHeap[ni];
    gOut[i] = pack_rgba8(tex.SampleLevel(gSmp, float2(0.5, 0.5), 0.0));
}
"#;

    // Write directly to RGBA8_UNORM RT (avoids Mesa llvmpipe LLVM 21.1.8 fragment-JIT issue
    // when NonUniformResourceIndex is combined with a fragment UAV store).
    let ps_hlsl = r#"
cbuffer RotParams : register(b0) {
    uint4 gRot;
};
SamplerState gSmp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint i = min((uint)floor(pos.x), 63u);
    uint idx = (i * gRot.y + gRot.x * gRot.z) & 63u;
    uint ni = NonUniformResourceIndex(idx);
    Texture2D<float4> tex = ResourceDescriptorHeap[ni];
    return tex.SampleLevel(gSmp, float2(0.5, 0.5), 0.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e531_b64_cs", cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e531_b64_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e531_b64_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let find_tex_arr = |b: &[D3d12ExecShaderBindingSpec]| -> (u32, u32) {
        let entry = b
            .iter()
            .find(|x| matches!(x.kind, 1 | 5 | 8))
            .unwrap_or_else(|| panic!("missing bindless texture array in {b:?}"));
        (entry.spirv_binding, entry.kind)
    };
    let (cs_tex_bind, cs_tex_kind) = find_tex_arr(&cs_b);
    let (ps_tex_bind, ps_tex_kind) = find_tex_arr(&ps_b);
    let cs_cb_bind = find_binding(&cs_b, 0, 0);
    let cs_smp_bind = find_binding(&cs_b, 3, 0);
    let cs_out_bind = find_binding(&cs_b, 4, 0);
    let ps_cb_bind = find_binding(&ps_b, 0, 0);
    let ps_smp_bind = find_binding(&ps_b, 3, 0);

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let gfx_psos = vec![base_gfx_pso(
        PSO_PS,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        1,
        false,
        false,
        D3D12_CMP_ALWAYS,
    )];

    let mut live_ids = [0u64; TEX_COUNT];
    let mut live_gen = [0u32; TEX_COUNT];
    let mut next_id = TEX_ID_BASE;
    let mut init_specs = vec![
        buf_spec(OUT_CS_ID, OUT_CS_BYTES, false, false),
        tex_spec(
            RT_PS_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            TEX_COUNT as u32,
            1,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(RB_CS_ID, OUT_CS_BYTES, false, true),
        buf_spec(RB_PS_ID, RB_PS_BYTES, false, true),
        buf_spec(CB_ROT_ID, 256, true, false),
        buf_spec(UPLOAD_ID, (TEX_BYTES * TEX_COUNT) as u64, true, false),
    ];
    let mut init_upload = Vec::with_capacity(TEX_BYTES * TEX_COUNT);
    let mut init_cmds = Vec::new();
    for slot in 0..TEX_COUNT {
        let id = next_id;
        next_id += 1;
        live_ids[slot] = id;
        live_gen[slot] = 0;
        init_specs.push(tex_spec(
            id,
            D3D12_RESOURCE_DIM_TEX2D,
            TEX_W,
            TEX_H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        let off = pack_solid_rgba_slice(
            &mut init_upload,
            TEX_W,
            TEX_H,
            1,
            TEX_RP,
            color_for(slot, 0),
        );
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_ID,
            src_offset: off,
            row_pitch: TEX_RP,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        });
    }
    exec.execute_batch(
        &init_specs,
        &[(UPLOAD_ID, init_upload.as_slice())],
        &[],
        &gfx_psos,
        &cmp_psos,
        &init_cmds,
        None,
    )
    .expect("entry531 bindless64 init upload");

    let mut vram_after_churn1: Option<u64> = None;
    let mut vram_final: Option<u64> = None;
    let mut churn_events = 0usize;

    for frame in 0..FRAMES {
        let mut frame_specs = Vec::new();
        let mut frame_uploads = Vec::new();
        let mut frame_cmds = Vec::new();

        // Mid-run churn at frames 3, 6, 9: destroy 16 rotating textures, retire, recreate with
        // brand-new IDs and new generation colors to stress deferred descriptor retirement and
        // standby slab recycling.
        if matches!(frame, 3 | 6 | 9) {
            let start = ((frame / 3) - 1) * 16;
            let mut old_ids = Vec::with_capacity(16);
            for &old in live_ids.iter().skip(start).take(16) {
                exec.destroy_resource(old);
                old_ids.push(old);
            }
            exec.wait_all_pending_submissions()
                .expect("wait before churn recreate");
            exec.retire_completed();
            let _ = exec.evict_resources(&old_ids);

            let mut churn_bytes = Vec::with_capacity(TEX_BYTES * 16);
            for slot in start..start + 16 {
                let new_id = next_id;
                next_id += 1;
                let new_gen = live_gen[slot] + 1;
                live_ids[slot] = new_id;
                live_gen[slot] = new_gen;
                frame_specs.push(tex_spec(
                    new_id,
                    D3D12_RESOURCE_DIM_TEX2D,
                    TEX_W,
                    TEX_H,
                    1,
                    1,
                    1,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    false,
                    false,
                ));
                let off = pack_solid_rgba_slice(
                    &mut churn_bytes,
                    TEX_W,
                    TEX_H,
                    1,
                    TEX_RP,
                    color_for(slot, new_gen),
                );
                frame_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: new_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: UPLOAD_ID,
                    src_offset: off,
                    row_pitch: TEX_RP,
                    width: TEX_W,
                    height: TEX_H,
                    depth: 1,
                });
            }
            frame_uploads.push((UPLOAD_ID, churn_bytes));
            churn_events += 1;
        }

        let stride = [1u32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37][frame];
        let shift = 7u32;
        frame_uploads.push((CB_ROT_ID, pack_cb_u32x4([frame as u32, stride, shift, 0])));

        let tex_array = D3d12ExecResolvedBinding::DescriptorArray(
            (0..TEX_COUNT as u32)
                .map(|i| {
                    (
                        i,
                        D3d12ExecResolvedBinding::texture_srv_2d(live_ids[i as usize], 0, 1),
                    )
                })
                .collect(),
        );

        let cs_slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: cs_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CB_ROT_ID,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_tex_bind,
                kind: cs_tex_kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: tex_array.clone(),
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_smp_bind,
                kind: 3,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: point_clamp_sampler(),
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_out_bind,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: OUT_CS_ID,
                    offset: 0,
                    size: OUT_CS_BYTES,
                },
            },
        ];

        let ps_slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: ps_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CB_ROT_ID,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_tex_bind,
                kind: ps_tex_kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: tex_array,
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_smp_bind,
                kind: 3,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: point_clamp_sampler(),
            },
        ];

        frame_cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        });
        frame_cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_CS_ID,
            dst_offset: 0,
            src_id: OUT_CS_ID,
            src_offset: 0,
            num_bytes: OUT_CS_BYTES,
        });
        frame_cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_PS_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        frame_cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            TEX_COUNT as f32,
            1.0,
            0.0,
            1.0,
        ]]));
        frame_cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0,
            0,
            TEX_COUNT as i32,
            1,
        ]]));
        frame_cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
        frame_cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PS,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        frame_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_PS_ID,
            dst_offset: 0,
            row_pitch: RT_PS_PITCH,
            width: TEX_COUNT as u32,
            height: 1,
            src_tex_id: RT_PS_ID,
            src_mip: 0,
            src_array_slice: 0,
        });

        let frame_upload_refs: Vec<(u64, &[u8])> = frame_uploads
            .iter()
            .map(|(id, bytes)| (*id, bytes.as_slice()))
            .collect();
        let out = exec
            .execute_batch(
                &frame_specs,
                &frame_upload_refs,
                &[
                    (RB_CS_ID, OUT_CS_BYTES as usize),
                    (RB_PS_ID, RB_PS_BYTES as usize),
                ],
                &[],
                &[],
                &frame_cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("entry531 bindless64 frame {frame} failed: {e:?}"));
        let cs_bytes = find_readback(&out.readback_buffers, RB_CS_ID);
        let ps_bytes = find_readback(&out.readback_buffers, RB_PS_ID);

        for i in 0..TEX_COUNT {
            let slot = ((i as u32 * stride + frame as u32 * shift) & 63) as usize;
            let exp = color_for(slot, live_gen[slot]);
            let cs_px = [
                cs_bytes[i * 4],
                cs_bytes[i * 4 + 1],
                cs_bytes[i * 4 + 2],
                cs_bytes[i * 4 + 3],
            ];
            let ps_px = [
                ps_bytes[i * 4],
                ps_bytes[i * 4 + 1],
                ps_bytes[i * 4 + 2],
                ps_bytes[i * 4 + 3],
            ];
            assert_rgba_near(
                cs_px,
                exp,
                1,
                &format!(
                    "bindless64 cs frame={frame} i={i} slot={slot} gen={}",
                    live_gen[slot]
                ),
            );
            assert_rgba_near(
                ps_px,
                exp,
                1,
                &format!(
                    "bindless64 ps frame={frame} i={i} slot={slot} gen={}",
                    live_gen[slot]
                ),
            );
        }

        if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
            if frame == 4 {
                vram_after_churn1 = Some(snap.used_bytes);
            } else if frame == FRAMES - 1 {
                vram_final = Some(snap.used_bytes);
            }
        }
    }

    assert_eq!(churn_events, 3);
    if let (Some(w), Some(l)) = (vram_after_churn1, vram_final) {
        let growth = l.saturating_sub(w);
        eprintln!(
            "[entry531] {adapter} bindless64 VRAM: frame4={w} frame11={l} growth={growth} is_software={is_software}"
        );
        if !is_software {
            assert_eq!(
                growth, 0,
                "expected 0 bytes VRAM growth across 12 rotated bindless64 frames with churn on hardware GPU"
            );
        }
    }

    let mut all_ids = Vec::with_capacity(TEX_COUNT + 6);
    all_ids.extend_from_slice(&live_ids);
    all_ids.extend_from_slice(&[
        OUT_CS_ID, RT_PS_ID, RB_CS_ID, RB_PS_ID, CB_ROT_ID, UPLOAD_ID,
    ]);
    for &rid in &all_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&all_ids);
    let (mat_res, mat_heaps) = exec.materialized_ids();
    assert!(
        mat_res.is_empty() && mat_heaps.is_empty(),
        "expected empty materialized IDs after teardown, got res={mat_res:?} heaps={mat_heaps:?}"
    );
    assert_clean_teardown(&exec, "entry531_bindless64");

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry531] PASS bindless64 x {FRAMES} rotated frames ({churn_events} churn cycles) on {adapter}"
    );
}
