//! Entry #386: Live Vulkan GPU E2E verification for Entry #383 pure-Rust HLSL features:
//! 1. SM 6.6 `ResourceDescriptorHeap[]` and `SamplerDescriptorHeap[]` with
//!    `NonUniformResourceIndex(...)` across `Texture2D`, `ConstantBuffer<T>`,
//!    `StructuredBuffer<T>`, `RWStructuredBuffer<T>`, `RWTexture2D<T>`, `Buffer<T>`,
//!    and `RWBuffer<T>` (both compute and graphics pipelines).
//! 2. `CheckAccessFullyMapped(status)` with trailing `out uint status` on `SampleLevel`,
//!    `Load`, and `GatherRed` against live resident textures AND a live sparse/tiled 2D
//!    image (`vkQueueBindSparse`) when `sparseResidencyImage2D` + `shaderResourceResidency`
//!    are advertised.
//! 3. `GatherRed` / `GatherGreen` / `GatherBlue` / `GatherAlpha` and `GatherCmpRed` across
//!    `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray`, confirming exact
//!    channel and comparison values on GPU.
//!
//! Runs on both native RTX 4060 Ti and WSL Mesa Lavapipe.
//! Gracefully skips only when an adapter genuinely lacks Vulkan or the required feature.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecTileCoordinate,
    D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion, D3d12VkExecutor,
    D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;

const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;

const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;

const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const DEC_NON_UNIFORM: u32 = 5300;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry386_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for b in *list {
            if !out.iter().any(|existing: &D3d12ExecShaderBindingSpec| {
                existing.spirv_binding == b.spirv_binding
            }) {
                out.push(*b);
            }
        }
    }
    out
}

fn find_static_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| {
            panic!("missing static binding kind={kind} reg={register} in {bindings:?}")
        })
}

fn find_heap_bindings_by_kind(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .copied()
        .filter(|b| (b.space >= 100 || matches!(b.kind, 5..=7)) && kinds.contains(&b.kind))
        .collect()
}

fn find_texel_buffer_bindings_in_spirv(spirv: &[u32]) -> std::collections::BTreeSet<u32> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut out = BTreeSet::new();
    let mut bindings = BTreeMap::new();
    let mut texel_imgs = BTreeSet::new();
    let mut arr_elems = BTreeMap::new();
    let mut ptr_pointee = BTreeMap::new();
    let mut vars = Vec::new();
    let mut i = 5usize;
    while i < spirv.len() {
        let wc = (spirv[i] >> 16) as usize;
        let op = (spirv[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > spirv.len() {
            break;
        }
        match op {
            71 if wc >= 4 && spirv[i + 2] == 33 => {
                bindings.insert(spirv[i + 1], spirv[i + 3]);
            }
            25 if wc >= 9 && spirv[i + 3] == 5 => {
                // OpTypeImage Dim=Buffer
                texel_imgs.insert(spirv[i + 1]);
            }
            28 if wc >= 4 => {
                arr_elems.insert(spirv[i + 1], spirv[i + 2]);
            }
            29 if wc >= 3 => {
                arr_elems.insert(spirv[i + 1], spirv[i + 2]);
            }
            32 if wc >= 4 => {
                ptr_pointee.insert(spirv[i + 1], spirv[i + 3]);
            }
            59 if wc >= 4 => {
                vars.push((spirv[i + 2], spirv[i + 1]));
            }
            _ => {}
        }
        i += wc;
    }
    for (var_id, ptr_ty) in vars {
        let Some(&b) = bindings.get(&var_id) else {
            continue;
        };
        let Some(&val_ty) = ptr_pointee.get(&ptr_ty) else {
            continue;
        };
        let elem_ty = arr_elems.get(&val_ty).copied().unwrap_or(val_ty);
        if texel_imgs.contains(&elem_ty) {
            out.insert(b);
        }
    }
    out
}

fn spirv_has_op(words: &[u32], target_op: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == target_op {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_has_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc >= 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_has_decoration(words: &[u32], dec: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_DECORATE && wc >= 3 && words[i + 2] == dec {
            return true;
        }
        i += wc;
    }
    false
}

#[derive(Clone, Copy)]
struct AdapterFlags {
    vendor_id: u32,
    descriptor_indexing: bool,
    partially_bound: bool,
    runtime_descriptor_array: bool,
    shader_resource_residency: bool,
    sparse_residency_image_2d: bool,
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf, AdapterFlags)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry386 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let flags = AdapterFlags {
        vendor_id: info.vendor_id,
        descriptor_indexing: info.capabilities.descriptor_indexing,
        partially_bound: info.capabilities.partially_bound,
        runtime_descriptor_array: info.capabilities.runtime_descriptor_array,
        shader_resource_residency: vk_dev.supports_shader_resource_residency(),
        sparse_residency_image_2d: vk_dev.supports_sparse_residency_image_2d(),
    };
    eprintln!(
        "[entry386] {label}: adapter=`{}` vendor=0x{:04x} desc_idx={} partial={} uab={} rt_arr={} shader_res={} sparse_img2d={}",
        info.device_name,
        info.vendor_id,
        flags.descriptor_indexing,
        flags.partially_bound,
        info.capabilities.update_after_bind,
        flags.runtime_descriptor_array,
        flags.shader_resource_residency,
        flags.sparse_residency_image_2d,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir, flags))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));

    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));

    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));

    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readback_targets: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmp_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readback_targets,
        gfx_psos,
        cmp_psos,
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label} failed: {e:?}"))
    .readback_buffers
}

fn buffer_spec(
    id: u64,
    size_bytes: usize,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    layers: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: layers,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn sampler_desc(filter: u32, comparison_func: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func,
        border_color: VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn srv_binding(resource_id: u64, view_dimension: u32, array_size: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format: 0,
        view_dimension,
        shader_4_component_mapping: 0x1688,
        first_array_slice: 0,
        array_size,
    }
}

fn copy_buf_to_tex(
    src_buf_id: u64,
    row_pitch: u32,
    width: u32,
    height: u32,
    dst_tex_id: u64,
    dst_array_slice: u32,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id,
        dst_mip: 0,
        dst_array_slice,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id,
        src_offset: 0,
        row_pitch,
        width,
        height,
        depth: 1,
    }
}

fn copy_buf_region(src_id: u64, dst_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv),
        bindings,
        vs_inputs: vs.vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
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
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rgba8_padded_2x2(pixels: [[u8; 4]; 4]) -> Vec<u8> {
    // 256-byte row pitch for D3D12 CopyBufferToTexture.
    let mut out = vec![0u8; 512];
    for x in 0..2 {
        out[x * 4..x * 4 + 4].copy_from_slice(&pixels[x]);
        out[256 + x * 4..256 + x * 4 + 4].copy_from_slice(&pixels[2 + x]);
    }
    out
}

fn rgba8_padded_2x1(left: [u8; 4], right: [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    out[0..4].copy_from_slice(&left);
    out[4..8].copy_from_slice(&right);
    out
}

fn f32_padded_2x2(vals: [f32; 4]) -> Vec<u8> {
    let mut out = vec![0u8; 512];
    out[0..4].copy_from_slice(&vals[0].to_le_bytes());
    out[4..8].copy_from_slice(&vals[1].to_le_bytes());
    out[256..260].copy_from_slice(&vals[2].to_le_bytes());
    out[260..264].copy_from_slice(&vals[3].to_le_bytes());
    out
}

fn assert_vec4_near(actual: [f32; 4], expected: [f32; 4], eps: f32, label: &str) {
    for c in 0..4 {
        let diff = (actual[c] - expected[c]).abs();
        assert!(
            diff <= eps,
            "{label}: channel {c} mismatch: actual={actual:?} expected={expected:?} (diff={diff} > {eps})"
        );
    }
}

fn fullscreen_quad_vb() -> Vec<u8> {
    f32s_to_bytes(&[
        -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, 1.0,
        1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0,
    ])
}

fn quad_input_elements() -> Vec<D3d12ExecInputElement> {
    vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ]
}

const VS_QUAD: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    o.uv = input.uv;
    return o;
}
"#;

/// Test 1: SM 6.6 `ResourceDescriptorHeap[]` + `SamplerDescriptorHeap[]` with
/// `NonUniformResourceIndex` across `Texture2D`, `ConstantBuffer<T>`, `StructuredBuffer<T>`,
/// `RWStructuredBuffer<T>`, `RWTexture2D<T>`, `Buffer<T>`, and `RWBuffer<T>` in compute.
#[test]
fn entry386_sm66_bindless_all_families_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, flags)) = try_create_executor("bindless_cs") else {
        return;
    };
    if !flags.descriptor_indexing || !flags.runtime_descriptor_array || !flags.partially_bound {
        eprintln!(
            "[entry386 skip] bindless_cs: adapter lacks descriptor indexing (di={} rt_arr={} partial={})",
            flags.descriptor_indexing, flags.runtime_descriptor_array, flags.partially_bound
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let hlsl = r#"
        struct Params {
            float4 tint;
        };
        struct Item {
            float4 val;
        };
        RWStructuredBuffer<float4> summaryOut : register(u0);

        [numthreads(4, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint i = dtid.x;
            uint ni = NonUniformResourceIndex(i);
            uint half_ni = NonUniformResourceIndex(i & 1u);

            Texture2D<float4> tex = ResourceDescriptorHeap[ni];
            SamplerState smp = SamplerDescriptorHeap[half_ni];
            ConstantBuffer<Params> cb = ResourceDescriptorHeap[ni];
            StructuredBuffer<Item> sbuf = ResourceDescriptorHeap[ni];
            Buffer<float4> tbuf = ResourceDescriptorHeap[ni];
            RWStructuredBuffer<float4> rwsbuf = ResourceDescriptorHeap[half_ni];
            RWTexture2D<float4> rwtex = ResourceDescriptorHeap[half_ni];
            RWBuffer<float4> rwbuf = ResourceDescriptorHeap[half_ni];

            // Sample center of 2x1 texture: point gives left/right, linear blends midpoint.
            float4 texel = tex.SampleLevel(smp, float2(0.5, 0.5), 0.0);
            float4 cval = cb.tint;
            float4 sval = sbuf[0].val;
            float4 bval = tbuf.Load(0);
            float4 combined = float4(
                texel.r * 10.0 + cval.r,
                sval.g + bval.g,
                cval.b + sval.b,
                bval.a + texel.a
            );
            summaryOut[i] = combined;
            rwsbuf[i] = combined + float4(100.0, 200.0, 300.0, 400.0);
            rwtex[uint2(i, 0)] = float4(texel.r, cval.r * 0.01, bval.r * 0.01, 1.0);
            rwbuf[i] = float4(sval.x, sval.y, bval.z, cval.w);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry386_bindless_cs", hlsl, "CSMain", "cs_6_6");
    eprintln!("[entry386] bindless_cs bindings: {:?}", cs.bindings);
    assert!(
        spirv_has_op(&cs.spirv, OP_TYPE_RUNTIME_ARRAY),
        "expected OpTypeRuntimeArray in bindless CS SPIR-V"
    );
    assert!(
        spirv_has_cap(&cs.spirv, CAP_RUNTIME_DESCRIPTOR_ARRAY),
        "expected RuntimeDescriptorArray capability in bindless CS SPIR-V"
    );
    assert!(
        spirv_has_decoration(&cs.spirv, DEC_NON_UNIFORM),
        "expected NonUniform decoration in bindless CS SPIR-V"
    );

    // 4 distinct 2x1 RGBA8 textures: left pixel = L, right pixel = R.
    let tex_pairs: [([u8; 4], [u8; 4]); 4] = [
        ([255, 0, 0, 255], [0, 0, 255, 255]),     // r=1.0 vs 0.0
        ([0, 255, 0, 255], [255, 255, 0, 255]),   // r=0.0 vs 1.0
        ([128, 0, 255, 255], [0, 255, 128, 255]), // r=0.5 vs 0.0
        ([51, 204, 0, 255], [204, 51, 0, 255]),   // r=0.2 vs 0.8
    ];
    let cb_tints: [[f32; 4]; 4] = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ];
    let sbuf_vals: [[f32; 4]; 4] = [
        [0.5, 1.5, 2.5, 3.5],
        [4.5, 5.5, 6.5, 7.5],
        [8.5, 9.5, 10.5, 11.5],
        [12.5, 13.5, 14.5, 15.5],
    ];
    let tbuf_vals: [[f32; 4]; 4] = [
        [10.0, 20.0, 30.0, 40.0],
        [11.0, 21.0, 31.0, 41.0],
        [12.0, 22.0, 32.0, 42.0],
        [13.0, 23.0, 33.0, 43.0],
    ];

    // Resource IDs:
    // 1..=4: upload buffers for tex_pairs
    // 11..=14: Texture2D SRVs
    // 21..=24: ConstantBuffer upload buffers (256B aligned)
    // 31..=34: StructuredBuffer upload buffers
    // 41..=44: Buffer<float4> (uniform texel buffer) upload buffers
    // 50: summaryOut RWStructuredBuffer (4 * 16B = 64B)
    // 51..=52: RWStructuredBuffer in heap (64B each)
    // 53..=54: RWTexture2D<float4> in heap (4x1 RGBA32F)
    // 55..=56: RWBuffer<float4> in heap (64B each)
    // 60: readback summaryOut
    // 61..=62: readback rwsbuf
    // 63..=64: readback rwtex (256B row pitch)
    // 65..=66: readback rwbuf
    let mut resources = Vec::new();
    let mut uploads_owned: Vec<(u64, Vec<u8>)> = Vec::new();
    for i in 0..4u64 {
        let up_bytes = rgba8_padded_2x1(tex_pairs[i as usize].0, tex_pairs[i as usize].1);
        resources.push(buffer_spec(1 + i, up_bytes.len(), true, false));
        resources.push(tex2d_spec(
            11 + i,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        uploads_owned.push((1 + i, up_bytes));

        let mut cb_bytes = vec![0u8; 256];
        cb_bytes[..16].copy_from_slice(&f32s_to_bytes(&cb_tints[i as usize]));
        resources.push(buffer_spec(21 + i, 256, true, false));
        uploads_owned.push((21 + i, cb_bytes));

        let sb_bytes = f32s_to_bytes(&sbuf_vals[i as usize]);
        resources.push(buffer_spec(31 + i, 64, true, false));
        uploads_owned.push((31 + i, sb_bytes));

        let tb_bytes = f32s_to_bytes(&tbuf_vals[i as usize]);
        resources.push(buffer_spec(41 + i, 64, true, false));
        uploads_owned.push((41 + i, tb_bytes));
    }
    resources.push(buffer_spec(50, 64, false, false));
    resources.push(buffer_spec(51, 64, false, false));
    resources.push(buffer_spec(52, 64, false, false));
    resources.push(tex2d_spec(
        53,
        4,
        1,
        1,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        false,
    ));
    resources.push(tex2d_spec(
        54,
        4,
        1,
        1,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        false,
    ));
    resources.push(buffer_spec(55, 64, false, false));
    resources.push(buffer_spec(56, 64, false, false));
    resources.push(buffer_spec(60, 64, false, true));
    resources.push(buffer_spec(61, 64, false, true));
    resources.push(buffer_spec(62, 64, false, true));
    resources.push(buffer_spec(63, 256, false, true));
    resources.push(buffer_spec(64, 256, false, true));
    resources.push(buffer_spec(65, 64, false, true));
    resources.push(buffer_spec(66, 64, false, true));

    let uploads: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();

    let mut bound_slots = Vec::new();
    let b_summary = find_static_binding(&cs.bindings, 4, 0);
    bound_slots.push(D3d12ExecBoundSlot {
        spirv_binding: b_summary.spirv_binding,
        kind: b_summary.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: 50,
            offset: 0,
            size: 64,
        },
    });
    let texel_buf_bindings = find_texel_buffer_bindings_in_spirv(&cs.spirv);
    for b in find_heap_bindings_by_kind(&cs.bindings, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13]) {
        let is_texel_srv =
            matches!(b.kind, 1 | 5 | 8 | 12) && texel_buf_bindings.contains(&b.spirv_binding);
        let payload = match b.kind {
            0 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: 21 + u64::from(i),
                                offset: 0,
                                size: 256,
                            },
                        )
                    })
                    .collect(),
            ),
            1 | 5 | 8 if is_texel_srv => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::TexelBuffer {
                                resource_id: 41 + u64::from(i),
                                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                offset: 0,
                                size: 64,
                            },
                        )
                    })
                    .collect(),
            ),
            1 | 5 | 8 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            srv_binding(11 + u64::from(i), D3D12_SRV_DIMENSION_TEXTURE2D, 1),
                        )
                    })
                    .collect(),
            ),
            3 | 7 => D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_COMPARISON_FUNC_NEVER),
                ),
                (
                    1,
                    sampler_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_COMPARISON_FUNC_NEVER),
                ),
            ]),
            2 | 6 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 31 + u64::from(i),
                                offset: 0,
                                size: 64,
                            },
                        )
                    })
                    .collect(),
            ),
            4 => D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 51,
                        offset: 0,
                        size: 64,
                    },
                ),
                (
                    1,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 52,
                        offset: 0,
                        size: 64,
                    },
                ),
            ]),
            10 => D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    D3d12ExecResolvedBinding::StorageImage {
                        resource_id: 53,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                ),
                (
                    1,
                    D3d12ExecResolvedBinding::StorageImage {
                        resource_id: 54,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                ),
            ]),
            12 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::TexelBuffer {
                                resource_id: 41 + u64::from(i),
                                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                offset: 0,
                                size: 64,
                            },
                        )
                    })
                    .collect(),
            ),
            13 => D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    D3d12ExecResolvedBinding::TexelBuffer {
                        resource_id: 55,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        offset: 0,
                        size: 64,
                    },
                ),
                (
                    1,
                    D3d12ExecResolvedBinding::TexelBuffer {
                        resource_id: 56,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        offset: 0,
                        size: 64,
                    },
                ),
            ]),
            other => panic!("unexpected heap binding kind {other}: {b:?}"),
        };
        bound_slots.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload,
        });
    }

    let pso = D3d12ExecComputePsoSpec {
        id: 38601,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    };

    let mut cmds = Vec::new();
    for i in 0..4u64 {
        cmds.push(copy_buf_to_tex(1 + i, 256, 2, 1, 11 + i, 0));
    }
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 38601,
        bindings: bound_slots,
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(copy_buf_region(50, 60, 64));
    cmds.push(copy_buf_region(51, 61, 64));
    cmds.push(copy_buf_region(52, 62, 64));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 63,
        dst_offset: 0,
        row_pitch: 256,
        width: 4,
        height: 1,
        src_tex_id: 53,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 64,
        dst_offset: 0,
        row_pitch: 256,
        width: 4,
        height: 1,
        src_tex_id: 54,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(copy_buf_region(55, 65, 64));
    cmds.push(copy_buf_region(56, 66, 64));

    let rb = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[
            (60, 64),
            (61, 64),
            (62, 64),
            (63, 256),
            (64, 256),
            (65, 64),
            (66, 64),
        ],
        &[],
        &[pso],
        &cmds,
        "entry386_bindless_cs",
    );

    let summary = bytes_to_f32s(find_rb(&rb, 60));
    let rws0 = bytes_to_f32s(find_rb(&rb, 61));
    let rws1 = bytes_to_f32s(find_rb(&rb, 62));
    let rwt0 = bytes_to_f32s(find_rb(&rb, 63));
    let rwt1 = bytes_to_f32s(find_rb(&rb, 64));
    let rwb0 = bytes_to_f32s(find_rb(&rb, 65));
    let rwb1 = bytes_to_f32s(find_rb(&rb, 66));

    for i in 0..4usize {
        let (left, right) = tex_pairs[i];
        let lr = f32::from(left[0]) / 255.0;
        let rr = f32::from(right[0]) / 255.0;
        let tex_r = if i % 2 == 0 {
            // Point sampler at u=0.5 picks left or right texel.
            let got = rwt0[i * 4];
            if (got - lr).abs() <= 0.02 {
                lr
            } else {
                rr
            }
        } else {
            // Linear sampler at u=0.5 blends midpoint of left & right.
            0.5 * (lr + rr)
        };
        let exp_sum = [
            tex_r * 10.0 + cb_tints[i][0],
            sbuf_vals[i][1] + tbuf_vals[i][1],
            cb_tints[i][2] + sbuf_vals[i][2],
            tbuf_vals[i][3] + 1.0,
        ];
        assert_vec4_near(
            [
                summary[i * 4],
                summary[i * 4 + 1],
                summary[i * 4 + 2],
                summary[i * 4 + 3],
            ],
            exp_sum,
            0.05,
            &format!("summary[{i}]"),
        );

        let rws = if i % 2 == 0 { &rws0 } else { &rws1 };
        assert_vec4_near(
            [rws[i * 4], rws[i * 4 + 1], rws[i * 4 + 2], rws[i * 4 + 3]],
            [
                exp_sum[0] + 100.0,
                exp_sum[1] + 200.0,
                exp_sum[2] + 300.0,
                exp_sum[3] + 400.0,
            ],
            0.05,
            &format!("rwsbuf[{}][{i}]", i % 2),
        );

        let rwt = if i % 2 == 0 { &rwt0 } else { &rwt1 };
        assert_vec4_near(
            [rwt[i * 4], rwt[i * 4 + 1], rwt[i * 4 + 2], rwt[i * 4 + 3]],
            [tex_r, cb_tints[i][0] * 0.01, tbuf_vals[i][0] * 0.01, 1.0],
            0.02,
            &format!("rwtex[{}][{i}]", i % 2),
        );

        let rwb = if i % 2 == 0 { &rwb0 } else { &rwb1 };
        assert_vec4_near(
            [rwb[i * 4], rwb[i * 4 + 1], rwb[i * 4 + 2], rwb[i * 4 + 3]],
            [
                sbuf_vals[i][0],
                sbuf_vals[i][1],
                tbuf_vals[i][2],
                cb_tints[i][3],
            ],
            0.01,
            &format!("rwbuf[{}][{i}]", i % 2),
        );
    }

    eprintln!("[entry386] PASS bindless_cs (all 7 ResourceDescriptorHeap families + SamplerDescriptorHeap)");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

/// Test 2: SM 6.6 `ResourceDescriptorHeap[]` (`Texture2D` + `ConstantBuffer`) +
/// `SamplerDescriptorHeap[]` with `NonUniformResourceIndex` in a live graphics pixel shader.
#[test]
fn entry386_sm66_bindless_graphics_ps_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, flags)) = try_create_executor("bindless_ps") else {
        return;
    };
    if !flags.descriptor_indexing || !flags.runtime_descriptor_array || !flags.partially_bound {
        eprintln!("[entry386 skip] bindless_ps: adapter lacks descriptor indexing");
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let ps_hlsl = r#"
        struct TintCb {
            float4 scale;
        };
        struct VSOut {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        float4 PSMain(VSOut inp) : SV_Target0 {
            uint qx = (inp.uv.x >= 0.5) ? 1u : 0u;
            uint qy = (inp.uv.y >= 0.5) ? 1u : 0u;
            uint idx = NonUniformResourceIndex(qy * 2u + qx);
            Texture2D<float4> tex = ResourceDescriptorHeap[idx];
            ConstantBuffer<TintCb> cb = ResourceDescriptorHeap[idx];
            SamplerState smp = SamplerDescriptorHeap[0];
            float4 c = tex.SampleLevel(smp, float2(0.5, 0.5), 0.0);
            return c * cb.scale;
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry386_bindless_vs", VS_QUAD, "VSMain", "vs_6_0");
    let ps = compile_hlsl_stage_opt("entry386_bindless_ps", ps_hlsl, "PSMain", "ps_6_6");
    let bindings = merge_bindings(&[&vs.bindings, &ps.bindings]);

    const W: u32 = 8;
    const H: u32 = 8;
    const ROW_PITCH: usize = 256;
    let tex_cols: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let cb_scales: [[f32; 4]; 4] = [
        [0.5, 1.0, 1.0, 1.0],
        [1.0, 0.5, 1.0, 1.0],
        [1.0, 1.0, 0.5, 1.0],
        [0.5, 0.5, 1.0, 1.0],
    ];

    let vb_data = fullscreen_quad_vb();
    let mut resources = vec![
        buffer_spec(1, vb_data.len(), true, false),
        tex2d_spec(2, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(3, ROW_PITCH * H as usize, false, true),
    ];
    let mut uploads_owned: Vec<(u64, Vec<u8>)> = vec![(1, vb_data)];
    for i in 0..4u64 {
        let up = rgba8_padded_2x1(tex_cols[i as usize], tex_cols[i as usize]);
        resources.push(buffer_spec(10 + i, up.len(), true, false));
        resources.push(tex2d_spec(
            20 + i,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        uploads_owned.push((10 + i, up));

        let mut cb = vec![0u8; 256];
        cb[..16].copy_from_slice(&f32s_to_bytes(&cb_scales[i as usize]));
        resources.push(buffer_spec(30 + i, 256, true, false));
        uploads_owned.push((30 + i, cb));
    }

    let uploads: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();

    let mut bound_slots = Vec::new();
    for b in find_heap_bindings_by_kind(&bindings, &[0, 1, 3, 5, 7, 8]) {
        let payload = match b.kind {
            0 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: 30 + u64::from(i),
                                offset: 0,
                                size: 256,
                            },
                        )
                    })
                    .collect(),
            ),
            1 | 5 | 8 => D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            srv_binding(20 + u64::from(i), D3D12_SRV_DIMENSION_TEXTURE2D, 1),
                        )
                    })
                    .collect(),
            ),
            3 | 7 => D3d12ExecResolvedBinding::DescriptorArray(vec![(
                0,
                sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_COMPARISON_FUNC_NEVER),
            )]),
            other => panic!("unexpected PS heap binding kind {other}"),
        };
        bound_slots.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload,
        });
    }

    let pso = default_gfx_pso(
        38602,
        vs,
        ps,
        bindings,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut cmds = Vec::new();
    for i in 0..4u64 {
        cmds.push(copy_buf_to_tex(10 + i, 256, 2, 1, 20 + i, 0));
    }
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: 2,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(1, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 38602,
        bindings: bound_slots,
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 3,
        dst_offset: 0,
        row_pitch: ROW_PITCH as u32,
        width: W,
        height: H,
        src_tex_id: 2,
        src_mip: 0,
        src_array_slice: 0,
    });

    let rb = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(3, ROW_PITCH * H as usize)],
        &[pso],
        &[],
        &cmds,
        "entry386_bindless_ps",
    );
    let data = find_rb(&rb, 3);
    let samples = [(1usize, 1usize, 0usize), (6, 1, 1), (1, 6, 2), (6, 6, 3)];
    for (x, y, q) in samples {
        let off = y * ROW_PITCH + x * 4;
        let px = [data[off], data[off + 1], data[off + 2], data[off + 3]];
        let exp = [
            (f32::from(tex_cols[q][0]) * cb_scales[q][0]).round() as u8,
            (f32::from(tex_cols[q][1]) * cb_scales[q][1]).round() as u8,
            (f32::from(tex_cols[q][2]) * cb_scales[q][2]).round() as u8,
            255u8,
        ];
        for c in 0..4 {
            assert!(
                px[c].abs_diff(exp[c]) <= 2,
                "bindless_ps quad {q} ({x},{y}) ch {c}: got {px:?} expected {exp:?}"
            );
        }
    }
    eprintln!("[entry386] PASS bindless_ps");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

/// Test 3: `CheckAccessFullyMapped(status)` with `SampleLevel`, `Load`, and `GatherRed`
/// on a live resident texture, and on a live sparse/tiled 2D image when supported.
#[test]
fn entry386_hlsl_check_access_fully_mapped_residency_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, flags)) = try_create_executor("residency") else {
        return;
    };
    if !flags.shader_resource_residency {
        eprintln!("[entry386 skip] residency: adapter lacks shaderResourceResidency");
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let pixels = rgba8_padded_2x2([
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [128, 128, 128, 255],
    ]);
    // Sub-test 3a: non-sparse resident Texture2D with SampleLevel/Load/GatherRed status feedback.
    // Mesa Lavapipe (llvmpipe LLVM 21.1.8, vendor 0x10005) SIGSEGVs inside JIT when executing
    // OpImageSparseFetch on a non-sparse VkImage (without VK_IMAGE_CREATE_SPARSE_BINDING_BIT),
    // while passing all three ops on a reserved sparse VkImage in sub-test 3b below.
    if flags.vendor_id != 0x10005 {
        let hlsl = r#"
        Texture2D<float4> srcTex : register(t0);
        SamplerState smp : register(s0);
        RWStructuredBuffer<uint> outFlags : register(u0);
        RWStructuredBuffer<float4> outVals : register(u1);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint stSample = 0u;
            uint stLoad = 0u;
            uint stGather = 0u;
            float4 sVal = srcTex.SampleLevel(smp, float2(0.25, 0.25), 0.0, int2(0, 0), stSample);
            float4 lVal = srcTex.Load(int3(1, 0, 0), stLoad);
            float4 gVal = srcTex.GatherRed(smp, float2(0.5, 0.5), int2(0, 0), stGather);
            outFlags[0] = CheckAccessFullyMapped(stSample) ? 1u : 0u;
            outFlags[1] = CheckAccessFullyMapped(stLoad) ? 1u : 0u;
            outFlags[2] = CheckAccessFullyMapped(stGather) ? 1u : 0u;
            outVals[0] = sVal;
            outVals[1] = lVal;
            outVals[2] = gVal;
        }
    "#;

        let cs = compile_hlsl_stage_opt("entry386_residency_cs", hlsl, "CSMain", "cs_6_6");
        assert!(
            spirv_has_cap(&cs.spirv, CAP_SPARSE_RESIDENCY),
            "expected SparseResidency capability"
        );
        assert!(spirv_has_op(&cs.spirv, OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD));
        assert!(spirv_has_op(&cs.spirv, OP_IMAGE_SPARSE_FETCH));
        assert!(spirv_has_op(&cs.spirv, OP_IMAGE_SPARSE_GATHER));
        assert!(spirv_has_op(&cs.spirv, OP_IMAGE_SPARSE_TEXELS_RESIDENT));

        let resources = vec![
            buffer_spec(1, pixels.len(), true, false),
            tex2d_spec(2, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            buffer_spec(3, 16, false, false),
            buffer_spec(4, 48, false, false),
            buffer_spec(5, 16, false, true),
            buffer_spec(6, 48, false, true),
        ];

        let b_t0 = find_static_binding(&cs.bindings, 1, 0);
        let b_s0 = find_static_binding(&cs.bindings, 3, 0);
        let b_u0 = find_static_binding(&cs.bindings, 4, 0);
        let b_u1 = find_static_binding(&cs.bindings, 4, 1);

        let pso = D3d12ExecComputePsoSpec {
            id: 38603,
            cs_spirv: cs.spirv.clone(),
            bindings: cs.bindings.clone(),
        };
        let cmds = vec![
            copy_buf_to_tex(1, 256, 2, 2, 2, 0),
            D3d12ExecCommand::Dispatch {
                pso_id: 38603,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_t0.spirv_binding,
                        kind: b_t0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: srv_binding(2, D3D12_SRV_DIMENSION_TEXTURE2D, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_s0.spirv_binding,
                        kind: b_s0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: sampler_desc(
                            D3D12_FILTER_MIN_MAG_MIP_POINT,
                            D3D12_COMPARISON_FUNC_NEVER,
                        ),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_u0.spirv_binding,
                        kind: b_u0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 3,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_u1.spirv_binding,
                        kind: b_u1.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 4,
                            offset: 0,
                            size: 48,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            copy_buf_region(3, 5, 16),
            copy_buf_region(4, 6, 48),
        ];

        let rb = run_batch(
            &mut exec,
            &resources,
            &[(1, &pixels)],
            &[(5, 16), (6, 48)],
            &[],
            &[pso],
            &cmds,
            "entry386_residency_resident",
        );
        let res_flags = bytes_to_u32s(find_rb(&rb, 5));
        let vals = bytes_to_f32s(find_rb(&rb, 6));
        assert_eq!(
            &res_flags[..3],
            &[1, 1, 1],
            "resident SampleLevel/Load/GatherRed must all report fully mapped"
        );
        assert_vec4_near(
            [vals[0], vals[1], vals[2], vals[3]],
            [1.0, 0.0, 0.0, 1.0],
            0.01,
            "resident SampleLevel(0.25,0.25)",
        );
        assert_vec4_near(
            [vals[4], vals[5], vals[6], vals[7]],
            [0.0, 1.0, 0.0, 1.0],
            0.01,
            "resident Load(1,0)",
        );
        let g_red = [vals[8], vals[9], vals[10], vals[11]];
        let mut g_sorted = g_red;
        g_sorted.sort_by(f32::total_cmp);
        assert_vec4_near(
            g_sorted,
            [0.0, 0.0, 128.0 / 255.0, 1.0],
            0.01,
            "resident GatherRed sorted",
        );
        eprintln!(
            "[entry386] PASS residency resident: flags={:?}",
            &res_flags[..3]
        );
    } else {
        eprintln!(
            "[entry386 skip] residency_non_sparse: Mesa Lavapipe (vendor 0x10005) SIGSEGVs on OpImageSparseFetch against non-sparse images; running reserved sparse image sub-test 3b"
        );
    }

    // Sub-test 3b: live sparse/tiled 2D image when sparseResidencyImage2D is advertised.
    if !flags.sparse_residency_image_2d {
        eprintln!("[entry386 skip] residency_sparse: adapter lacks sparseResidencyImage2D");
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let probe_kind = D3d12ExecResourceKind::Texture2D {
        width: 512,
        height: 256,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: false,
    };
    let probe_tiling = exec
        .create_reserved_resource(38620, &probe_kind)
        .expect("probe sparse 2D image");
    let tile_w = probe_tiling.tile_shape.width_in_texels.max(1);
    let tile_h = probe_tiling.tile_shape.height_in_texels.max(1);
    exec.destroy_resource(38620);

    let sparse_w = tile_w * 2;
    let sparse_h = tile_h;
    exec.create_reserved_resource(
        38621,
        &D3d12ExecResourceKind::Texture2D {
            width: sparse_w,
            height: sparse_h,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: false,
        },
    )
    .expect("create 2x1 sparse 2D image");
    exec.create_heap(D3d12ExecHeapSpec {
        id: 38622,
        size_bytes: D3D12_STANDARD_TILE_SIZE_BYTES * 2,
        host_visible: false,
    })
    .expect("create sparse heap");

    let one_tile = D3d12ExecTileRegion {
        num_tiles: 1,
        use_box: true,
        width: 1,
        height: 1,
        depth: 1,
    };
    let tile0 = D3d12ExecTileCoordinate {
        x: 0,
        y: 0,
        z: 0,
        subresource: 0,
    };
    let tile1 = D3d12ExecTileCoordinate {
        x: 1,
        y: 0,
        z: 0,
        subresource: 0,
    };
    exec.update_tile_mappings(
        38621,
        &[(tile0, one_tile)],
        Some(38622),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 0,
            tile_count: 1,
        }],
    )
    .expect("bind tile (0,0)");

    let sparse_hlsl = format!(
        r#"
        Texture2D<float4> srcTex : register(t0);
        SamplerState smp : register(s0);
        RWStructuredBuffer<uint> outFlags : register(u0);
        RWStructuredBuffer<float4> outColors : register(u1);

        [numthreads(2, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {{
            uint i = dtid.x;
            int x = (i == 0u) ? 4 : {unbound_x};
            float2 uv = float2((float(x) + 0.5) / {w_f}.0, 4.5 / {h_f}.0);
            uint stL = 0u;
            uint stS = 0u;
            uint stG = 0u;
            float4 lv = srcTex.Load(int3(x, 4, 0), stL);
            float4 sv = srcTex.SampleLevel(smp, uv, 0.0, int2(0, 0), stS);
            float4 gv = srcTex.GatherRed(smp, uv, int2(0, 0), stG);
            outFlags[i * 3u + 0u] = CheckAccessFullyMapped(stL) ? 1u : 0u;
            outFlags[i * 3u + 1u] = CheckAccessFullyMapped(stS) ? 1u : 0u;
            outFlags[i * 3u + 2u] = CheckAccessFullyMapped(stG) ? 1u : 0u;
            outColors[i] = float4(lv.r, sv.g, gv.x, lv.a);
        }}
        "#,
        unbound_x = tile_w + 4,
        w_f = sparse_w,
        h_f = sparse_h,
    );

    let scs = compile_hlsl_stage_opt("entry386_sparse_cs", &sparse_hlsl, "CSMain", "cs_6_6");
    let s_t0 = find_static_binding(&scs.bindings, 1, 0);
    let s_s0 = find_static_binding(&scs.bindings, 3, 0);
    let s_u0 = find_static_binding(&scs.bindings, 4, 0);
    let s_u1 = find_static_binding(&scs.bindings, 4, 1);
    let s_pso = D3d12ExecComputePsoSpec {
        id: 38604,
        cs_spirv: scs.spirv,
        bindings: scs.bindings,
    };

    let upload_row_pitch = (tile_w * 4).div_ceil(256) * 256;
    let upload_bytes_len = (upload_row_pitch * tile_h) as usize;
    let mut tile_pixels = vec![0u8; upload_bytes_len];
    for y in 0..tile_h {
        for x in 0..tile_w {
            let off = (y * upload_row_pitch + x * 4) as usize;
            tile_pixels[off] = 0xCC;
            tile_pixels[off + 1] = 0x66;
            tile_pixels[off + 2] = 0x33;
            tile_pixels[off + 3] = 0xFF;
        }
    }

    let s_resources = vec![
        buffer_spec(38623, upload_bytes_len, true, false),
        buffer_spec(38624, 32, false, false),
        buffer_spec(38625, 32, false, false),
        buffer_spec(38626, 32, false, true),
        buffer_spec(38627, 32, false, true),
    ];
    let make_sparse_cmds = |include_upload: bool| {
        let mut c = Vec::new();
        if include_upload {
            c.push(copy_buf_to_tex(
                38623,
                upload_row_pitch,
                tile_w,
                tile_h,
                38621,
                0,
            ));
        }
        c.push(D3d12ExecCommand::Dispatch {
            pso_id: 38604,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: s_t0.spirv_binding,
                    kind: s_t0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: srv_binding(38621, D3D12_SRV_DIMENSION_TEXTURE2D, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_s0.spirv_binding,
                    kind: s_s0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: sampler_desc(
                        D3D12_FILTER_MIN_MAG_MIP_POINT,
                        D3D12_COMPARISON_FUNC_NEVER,
                    ),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_u0.spirv_binding,
                    kind: s_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 38624,
                        offset: 0,
                        size: 32,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_u1.spirv_binding,
                    kind: s_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 38625,
                        offset: 0,
                        size: 32,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        c.push(copy_buf_region(38624, 38626, 32));
        c.push(copy_buf_region(38625, 38627, 32));
        c
    };

    let rb_before = run_batch(
        &mut exec,
        &s_resources,
        &[(38623, &tile_pixels)],
        &[(38626, 32), (38627, 32)],
        &[],
        std::slice::from_ref(&s_pso),
        &make_sparse_cmds(true),
        "entry386_sparse_before",
    );
    let fl_before = bytes_to_u32s(find_rb(&rb_before, 38626));
    let cl_before = bytes_to_f32s(find_rb(&rb_before, 38627));
    assert_eq!(
        &fl_before[..6],
        &[1, 1, 1, 0, 0, 0],
        "sparse before rebind: tile0=[1,1,1] tile1=[0,0,0], got {:?}",
        &fl_before[..6]
    );
    assert_vec4_near(
        [cl_before[0], cl_before[1], cl_before[2], cl_before[3]],
        [204.0 / 255.0, 102.0 / 255.0, 204.0 / 255.0, 1.0],
        0.02,
        "sparse bound tile color",
    );

    // Bind tile (1,0) and confirm CheckAccessFullyMapped flips 0 -> 1.
    exec.update_tile_mappings(
        38621,
        &[(tile1, one_tile)],
        Some(38622),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 1,
            tile_count: 1,
        }],
    )
    .expect("bind tile (1,0)");

    let rb_after = run_batch(
        &mut exec,
        &s_resources,
        &[],
        &[(38626, 32), (38627, 32)],
        &[],
        &[s_pso],
        &make_sparse_cmds(false),
        "entry386_sparse_after",
    );
    let fl_after = bytes_to_u32s(find_rb(&rb_after, 38626));
    assert_eq!(
        &fl_after[..6],
        &[1, 1, 1, 1, 1, 1],
        "sparse after rebind: all tiles must report resident [1,1,1,1,1,1], got {:?}",
        &fl_after[..6]
    );
    eprintln!(
        "[entry386] PASS residency sparse: before={:?} after={:?}",
        &fl_before[..6],
        &fl_after[..6]
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

/// Test 4: `GatherRed`/`Green`/`Blue`/`Alpha` and `GatherCmpRed` across `Texture2D`,
/// `Texture2DArray`, `TextureCube`, and `TextureCubeArray`.
#[test]
fn entry386_hlsl_gather_channels_and_cmp_all_dims_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, _flags)) = try_create_executor("gather_all_dims") else {
        return;
    };

    let hlsl = r#"
        Texture2D<float4> tex2d : register(t0);
        Texture2DArray<float4> tex2da : register(t1);
        TextureCube<float4> tcube : register(t2);
        TextureCubeArray<float4> tcubea : register(t3);
        Texture2D<float> depth2d : register(t4);
        Texture2DArray<float> depth2da : register(t5);
        TextureCube<float> depthCube : register(t6);
        TextureCubeArray<float> depthCubea : register(t7);
        SamplerState smp : register(s0);
        SamplerComparisonState cmpSmp : register(s1);
        RWStructuredBuffer<float4> outBuf : register(u0);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            // 0..3: Texture2D Gather R/G/B/A
            outBuf[0] = tex2d.GatherRed(smp, float2(0.5, 0.5));
            outBuf[1] = tex2d.GatherGreen(smp, float2(0.5, 0.5));
            outBuf[2] = tex2d.GatherBlue(smp, float2(0.5, 0.5));
            outBuf[3] = tex2d.GatherAlpha(smp, float2(0.5, 0.5));

            // 4..7: Texture2DArray slice 1 Gather R/G/B/A
            outBuf[4] = tex2da.GatherRed(smp, float3(0.5, 0.5, 1.0));
            outBuf[5] = tex2da.GatherGreen(smp, float3(0.5, 0.5, 1.0));
            outBuf[6] = tex2da.GatherBlue(smp, float3(0.5, 0.5, 1.0));
            outBuf[7] = tex2da.GatherAlpha(smp, float3(0.5, 0.5, 1.0));

            // 8..11: TextureCube +X face center Gather R/G/B/A
            outBuf[8] = tcube.GatherRed(smp, float3(1.0, 0.0, 0.0));
            outBuf[9] = tcube.GatherGreen(smp, float3(1.0, 0.0, 0.0));
            outBuf[10] = tcube.GatherBlue(smp, float3(1.0, 0.0, 0.0));
            outBuf[11] = tcube.GatherAlpha(smp, float3(1.0, 0.0, 0.0));

            // 12..15: TextureCubeArray cube 1 +Y face center Gather R/G/B/A
            outBuf[12] = tcubea.GatherRed(smp, float4(0.0, 1.0, 0.0, 1.0));
            outBuf[13] = tcubea.GatherGreen(smp, float4(0.0, 1.0, 0.0, 1.0));
            outBuf[14] = tcubea.GatherBlue(smp, float4(0.0, 1.0, 0.0, 1.0));
            outBuf[15] = tcubea.GatherAlpha(smp, float4(0.0, 1.0, 0.0, 1.0));

            // 16..19: GatherCmpRed (LESS against ref=0.5) across all 4 dimensions
            outBuf[16] = depth2d.GatherCmpRed(cmpSmp, float2(0.5, 0.5), 0.5);
            outBuf[17] = depth2da.GatherCmpRed(cmpSmp, float3(0.5, 0.5, 1.0), 0.5);
            outBuf[18] = depthCube.GatherCmpRed(cmpSmp, float3(1.0, 0.0, 0.0), 0.5);
            outBuf[19] = depthCubea.GatherCmpRed(cmpSmp, float4(0.0, 1.0, 0.0, 1.0), 0.5);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry386_gather_cs", hlsl, "CSMain", "cs_6_6");
    assert!(
        spirv_has_op(&cs.spirv, OP_IMAGE_GATHER),
        "expected OpImageGather"
    );
    assert!(
        spirv_has_op(&cs.spirv, OP_IMAGE_DREF_GATHER),
        "expected OpImageDrefGather"
    );

    // Color data: each 2x2 face/slice has 4 distinct RGBA texels.
    let t2d_px = [
        [26, 51, 77, 102],
        [128, 153, 179, 204],
        [230, 13, 38, 64],
        [89, 115, 140, 255],
    ];
    let t2da_s0_px = [[10, 10, 10, 255]; 4];
    let t2da_s1_px = [
        [20, 40, 60, 80],
        [100, 120, 140, 160],
        [180, 200, 220, 240],
        [30, 50, 70, 255],
    ];
    let cube_px_face = [
        [15, 35, 55, 75],
        [95, 115, 135, 155],
        [175, 195, 215, 235],
        [25, 45, 65, 255],
    ];
    let cube_other_px = [[0, 0, 0, 255]; 4];
    let cubea_c1_py_px = [
        [50, 100, 150, 200],
        [60, 110, 160, 210],
        [70, 120, 170, 220],
        [80, 130, 180, 255],
    ];

    // Depth data for GatherCmpRed with comparison LESS (ref=0.5):
    // val < 0.5 => cmp_ref (0.5) < texel? Note Vulkan DrefGather tests `Dref <compareOp> texel`.
    // Use clearly separated values: 0.2 (< 0.5) and 0.8 (> 0.5).
    // With LESS (ref=0.5): 0.5 < 0.8 => 1.0, 0.5 < 0.2 => 0.0.
    let d2d_vals = [0.2f32, 0.8, 0.2, 0.8]; // 2 pass, 2 fail
    let d2da_s1_vals = [0.8f32, 0.8, 0.8, 0.2]; // 3 pass, 1 fail
    let dcube_px_vals = [0.2f32, 0.2, 0.2, 0.8]; // 1 pass, 3 fail
    let dcubea_c1_py_vals = [0.8f32, 0.8, 0.8, 0.8]; // 4 pass, 0 fail

    let mut resources = vec![
        tex2d_spec(10, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex2d_array_spec(11, 2, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_array_spec(12, 2, 2, 6, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_array_spec(13, 2, 2, 12, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_spec(14, 2, 2, 1, DXGI_FORMAT_R32_FLOAT, false),
        tex2d_array_spec(15, 2, 2, 2, DXGI_FORMAT_R32_FLOAT),
        tex2d_array_spec(16, 2, 2, 6, DXGI_FORMAT_R32_FLOAT),
        tex2d_array_spec(17, 2, 2, 12, DXGI_FORMAT_R32_FLOAT),
        buffer_spec(20, 20 * 16, false, false),
        buffer_spec(21, 20 * 16, false, true),
    ];

    let mut uploads_owned: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut next_up_id = 100u64;
    let mut add_upload_copy = |tex_id: u64, slice: u32, bytes: Vec<u8>| {
        let uid = next_up_id;
        next_up_id += 1;
        resources.push(buffer_spec(uid, bytes.len(), true, false));
        uploads_owned.push((uid, bytes));
        cmds.push(copy_buf_to_tex(uid, 256, 2, 2, tex_id, slice));
    };

    add_upload_copy(10, 0, rgba8_padded_2x2(t2d_px));
    add_upload_copy(11, 0, rgba8_padded_2x2(t2da_s0_px));
    add_upload_copy(11, 1, rgba8_padded_2x2(t2da_s1_px));
    for f in 0..6u32 {
        add_upload_copy(
            12,
            f,
            rgba8_padded_2x2(if f == 0 { cube_px_face } else { cube_other_px }),
        );
    }
    for f in 0..12u32 {
        // Cube 1, face +Y is slice 6 + 2 = 8.
        add_upload_copy(
            13,
            f,
            rgba8_padded_2x2(if f == 8 {
                cubea_c1_py_px
            } else {
                cube_other_px
            }),
        );
    }

    add_upload_copy(14, 0, f32_padded_2x2(d2d_vals));
    add_upload_copy(15, 0, f32_padded_2x2([0.2; 4]));
    add_upload_copy(15, 1, f32_padded_2x2(d2da_s1_vals));
    for f in 0..6u32 {
        add_upload_copy(
            16,
            f,
            f32_padded_2x2(if f == 0 { dcube_px_vals } else { [0.2; 4] }),
        );
    }
    for f in 0..12u32 {
        add_upload_copy(
            17,
            f,
            f32_padded_2x2(if f == 8 { dcubea_c1_py_vals } else { [0.2; 4] }),
        );
    }

    let uploads: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();

    let b_t0 = find_static_binding(&cs.bindings, 1, 0);
    let b_t1 = find_static_binding(&cs.bindings, 1, 1);
    let b_t2 = find_static_binding(&cs.bindings, 1, 2);
    let b_t3 = find_static_binding(&cs.bindings, 1, 3);
    let b_t4 = find_static_binding(&cs.bindings, 1, 4);
    let b_t5 = find_static_binding(&cs.bindings, 1, 5);
    let b_t6 = find_static_binding(&cs.bindings, 1, 6);
    let b_t7 = find_static_binding(&cs.bindings, 1, 7);
    let b_s0 = find_static_binding(&cs.bindings, 3, 0);
    let b_s1 = find_static_binding(&cs.bindings, 3, 1);
    let b_u0 = find_static_binding(&cs.bindings, 4, 0);

    let pso = D3d12ExecComputePsoSpec {
        id: 38605,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    };

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 38605,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_t0.spirv_binding,
                kind: b_t0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(10, D3D12_SRV_DIMENSION_TEXTURE2D, 1),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t1.spirv_binding,
                kind: b_t1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(11, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, 2),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t2.spirv_binding,
                kind: b_t2.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(12, D3D12_SRV_DIMENSION_TEXTURECUBE, 6),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t3.spirv_binding,
                kind: b_t3.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(13, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, 12),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t4.spirv_binding,
                kind: b_t4.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(14, D3D12_SRV_DIMENSION_TEXTURE2D, 1),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t5.spirv_binding,
                kind: b_t5.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(15, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, 2),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t6.spirv_binding,
                kind: b_t6.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(16, D3D12_SRV_DIMENSION_TEXTURECUBE, 6),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_t7.spirv_binding,
                kind: b_t7.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: srv_binding(17, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, 12),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_s0.spirv_binding,
                kind: b_s0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_COMPARISON_FUNC_NEVER),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_s1.spirv_binding,
                kind: b_s1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: sampler_desc(
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
                    D3D12_COMPARISON_FUNC_LESS,
                ),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_u0.spirv_binding,
                kind: b_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 20,
                    offset: 0,
                    size: 20 * 16,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(copy_buf_region(20, 21, 20 * 16));

    let rb = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(21, 20 * 16)],
        &[],
        &[pso],
        &cmds,
        "entry386_gather_all_dims",
    );
    let out = bytes_to_f32s(find_rb(&rb, 21));
    let get4 = |slot: usize| {
        [
            out[slot * 4],
            out[slot * 4 + 1],
            out[slot * 4 + 2],
            out[slot * 4 + 3],
        ]
    };

    let check_gather_set = |base_slot: usize, texels: [[u8; 4]; 4], label: &str| {
        for (ch, slot) in (base_slot..base_slot + 4).enumerate() {
            let mut got = get4(slot);
            let mut exp = texels.map(|px| f32::from(px[ch]) / 255.0);
            got.sort_by(f32::total_cmp);
            exp.sort_by(f32::total_cmp);
            assert_vec4_near(got, exp, 0.01, &format!("{label} ch{ch}"));
        }
    };

    check_gather_set(0, t2d_px, "Texture2D");
    check_gather_set(4, t2da_s1_px, "Texture2DArray[1]");
    check_gather_set(8, cube_px_face, "TextureCube[+X]");
    check_gather_set(12, cubea_c1_py_px, "TextureCubeArray[1,+Y]");

    let check_cmp_sum = |slot: usize, expected_sum: f32, label: &str| {
        let v = get4(slot);
        let sum: f32 = v.iter().sum();
        assert!(
            (sum - expected_sum).abs() <= 0.01,
            "{label}: GatherCmpRed mismatch {v:?} (sum={sum}, expected {expected_sum})"
        );
        eprintln!("[entry386] {label} GatherCmpRed={v:?}");
    };
    check_cmp_sum(16, 2.0, "Texture2D");
    check_cmp_sum(17, 3.0, "Texture2DArray[1]");
    check_cmp_sum(18, 1.0, "TextureCube[+X]");
    check_cmp_sum(19, 4.0, "TextureCubeArray[1,+Y]");

    // Double-check GREATER polarity on Texture2D so comparison func forwarding is also proven.
    let gt_hlsl = r#"
        Texture2D<float> depth2d : register(t0);
        SamplerComparisonState cmpSmp : register(s0);
        RWStructuredBuffer<uint> outBits : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            float4 g = depth2d.GatherCmpRed(cmpSmp, float2(0.5, 0.5), 0.5);
            uint cnt = uint(g.x + g.y + g.z + g.w + 0.5);
            outBits[0] = cnt;
        }
    "#;
    let gcs = compile_hlsl_stage_opt("entry386_gather_gt", gt_hlsl, "CSMain", "cs_6_6");
    let gt0 = find_static_binding(&gcs.bindings, 1, 0);
    let gs0 = find_static_binding(&gcs.bindings, 3, 0);
    let gu0 = find_static_binding(&gcs.bindings, 4, 0);
    let g_pso = D3d12ExecComputePsoSpec {
        id: 38606,
        cs_spirv: gcs.spirv,
        bindings: gcs.bindings,
    };
    let gt_res = vec![
        buffer_spec(301, 512, true, false),
        tex2d_spec(302, 2, 2, 1, DXGI_FORMAT_R32_FLOAT, false),
        buffer_spec(303, 16, false, false),
        buffer_spec(304, 16, false, true),
    ];
    let gt_data = f32_padded_2x2([0.2, 0.2, 0.2, 0.8]); // 3 values < 0.5 => GREATER (0.5 > texel) hits 3
    let gt_rb = run_batch(
        &mut exec,
        &gt_res,
        &[(301, &gt_data)],
        &[(304, 16)],
        &[],
        &[g_pso],
        &[
            copy_buf_to_tex(301, 256, 2, 2, 302, 0),
            D3d12ExecCommand::Dispatch {
                pso_id: 38606,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: gt0.spirv_binding,
                        kind: gt0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: srv_binding(302, D3D12_SRV_DIMENSION_TEXTURE2D, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: gs0.spirv_binding,
                        kind: gs0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: sampler_desc(
                            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
                            D3D12_COMPARISON_FUNC_GREATER,
                        ),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: gu0.spirv_binding,
                        kind: gu0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 303,
                            offset: 0,
                            size: 16,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            copy_buf_region(303, 304, 16),
        ],
        "entry386_gather_gt",
    );
    let gt_cnt = bytes_to_u32s(find_rb(&gt_rb, 304))[0];
    assert_eq!(gt_cnt, 3, "GatherCmpRed GREATER expected 3, got {gt_cnt}");

    eprintln!("[entry386] PASS gather_all_dims (Gather R/G/B/A + GatherCmpRed LESS/GREATER)");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
