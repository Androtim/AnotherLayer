//! Entry #375: Live Vulkan GPU E2E verification for:
//! 1. Indexed `Buffer<uint> arr[3]` and `RWBuffer<uint> arr[2]` texel-buffer
//!    descriptor arrays (constant and `NonUniformResourceIndex` dynamic indexing
//!    plus `InterlockedAdd` atomics) with exact numeric readback.
//! 2. Sparse and empty texel-buffer descriptor arrays (including `Buffer<float4>`
//!    fallback format matching) ensuring unbound array slots receive valid
//!    fallback buffer views without Vulkan validation issues.
//! 3. `Texture3D<float4>` / `RWTexture3D<float4>` 3D volume mip-slice writes
//!    (mips 0, 1, 2) and SRV `Load` / `SampleLevel` readback across all voxels.
//! 4. `TextureCubeArray<float4>` sampling across 2 cubemaps (12 faces) with
//!    exact color readback for every cardinal direction and array slice.
//! 5. `ExecuteIndirect` GPU-driven `DispatchIndirect` (at non-zero argument
//!    offset) and `DrawIndexedIndirect` (with GPU-written count buffer,
//!    non-zero count offset, and padded 32-byte stride) verified via exact
//!    buffer and pixel readback.
//!
//! All live GPU tests skip gracefully when no Vulkan adapter is available.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry375_{label}_{nanos}"));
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

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
}

fn patch_texel_buffer_nonuniform_spirv(words: &[u32]) -> Vec<u32> {
    // Adds UniformTexelBuffer/StorageTexelBuffer array dynamic & non-uniform indexing capabilities
    // (5304, 5305, 5308, 5309) and decorates OpImageTexelPointer results fed by a NonUniform
    // pointer with NonUniform (5300).
    let mut non_uniform_ptrs = BTreeSet::new();
    let mut texel_ptrs = Vec::new();
    let mut idx = 5usize;
    let mut cap_insert_at = 5usize;
    let mut dec_insert_at = 5usize;
    let mut saw_dec = false;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        if wc == 0 || wc > words.len() - idx {
            break;
        }
        match op {
            17 => cap_insert_at = idx + wc, // OpCapability
            71 if wc >= 3 => {
                saw_dec = true;
                dec_insert_at = idx + wc;
                if words[idx + 2] == 5300 {
                    non_uniform_ptrs.insert(words[idx + 1]);
                }
            }
            72 => {
                saw_dec = true;
                dec_insert_at = idx + wc;
            }
            60 if wc >= 4 => {
                // OpImageTexelPointer: result_type, result, image_ptr, coord, sample
                if non_uniform_ptrs.contains(&words[idx + 3]) {
                    texel_ptrs.push(words[idx + 2]);
                }
            }
            _ if !saw_dec && matches!(op, 14 | 15 | 16 | 10 | 11 | 5 | 6 | 7 | 8) => {
                dec_insert_at = idx + wc;
            }
            _ => {}
        }
        idx += wc;
    }
    let mut out = Vec::with_capacity(words.len() + 8 + texel_ptrs.len() * 3);
    out.extend_from_slice(&words[..cap_insert_at]);
    for cap in [5304u32, 5305, 5308, 5309] {
        out.push((2 << 16) | 17);
        out.push(cap);
    }
    out.extend_from_slice(&words[cap_insert_at..dec_insert_at]);
    for ptr_id in texel_ptrs {
        out.push((3 << 16) | 71);
        out.push(ptr_id);
        out.push(5300);
    }
    out.extend_from_slice(&words[dec_insert_at..]);
    validate_spirv(&out).expect("patched texel buffer SPIR-V must be valid");
    out
}

fn find_binding_any(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={register} in {bindings:?}"))
}

fn build_tex3d_write_spirv() -> Vec<u32> {
    // Minimal SPIR-V 1.4 compute shader writing RGBA8 values into RWTexture3D (binding 0)
    // using cbuffer MipParams { uint mip_id, w, h, d } at binding 1.
    let mut header = vec![0x0723_0203u32, 0x0001_0400, 0, 128, 0];
    let mut body = Vec::new();
    let emit = |buf: &mut Vec<u32>, op: u16, ops: &[u32]| {
        buf.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        buf.extend_from_slice(ops);
    };
    let emit_str = |buf: &mut Vec<u32>, op: u16, prefix: &[u32], s: &str, suffix: &[u32]| {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        let s_words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut ops = Vec::with_capacity(prefix.len() + s_words.len() + suffix.len());
        ops.extend_from_slice(prefix);
        ops.extend_from_slice(&s_words);
        ops.extend_from_slice(suffix);
        emit(buf, op, &ops);
    };

    // Capabilities & memory model
    emit(&mut body, 17, &[1]); // Capability Shader
    emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
                                  // EntryPoint GLCompute %1 "main" %20 %21 %22
    emit_str(&mut body, 15, &[5, 1], "main", &[20, 21, 22]);
    // ExecutionMode %1 LocalSize 8 8 4
    emit(&mut body, 16, &[1, 17, 8, 8, 4]);
    // Decorations
    emit(&mut body, 71, &[20, 11, 28]); // BuiltIn GlobalInvocationId
    emit(&mut body, 71, &[21, 34, 0]); // DescriptorSet 0
    emit(&mut body, 71, &[21, 33, 0]); // Binding 0 (RWTexture3D)
    emit(&mut body, 71, &[22, 34, 0]); // DescriptorSet 0
    emit(&mut body, 71, &[22, 33, 1]); // Binding 1 (cbuffer MipParams)
    emit(&mut body, 71, &[12, 2]); // Block
    emit(&mut body, 72, &[12, 0, 35, 0]); // Member 0 Offset 0
    emit(&mut body, 72, &[12, 1, 35, 4]); // Member 1 Offset 4
    emit(&mut body, 72, &[12, 2, 35, 8]); // Member 2 Offset 8
    emit(&mut body, 72, &[12, 3, 35, 12]); // Member 3 Offset 12
                                           // Types
    emit(&mut body, 19, &[2]); // void
    emit(&mut body, 20, &[3]); // bool
    emit(&mut body, 21, &[4, 32, 0]); // u32
    emit(&mut body, 22, &[5, 32]); // f32
    emit(&mut body, 23, &[6, 4, 3]); // uvec3
    emit(&mut body, 23, &[7, 5, 4]); // vec4
                                     // OpTypeImage: f32, Dim=3D(2), Depth=0, Arrayed=0, MS=0, Sampled=2, Format=Rgba8(4)
    emit(&mut body, 25, &[8, 5, 2, 0, 0, 0, 2, 4]);
    emit(&mut body, 32, &[9, 1, 6]); // ptr Input uvec3
    emit(&mut body, 32, &[10, 0, 8]); // ptr UniformConstant image3D
    emit(&mut body, 30, &[12, 4, 4, 4, 4]); // struct { u32, u32, u32, u32 }
    emit(&mut body, 32, &[13, 2, 12]); // ptr Uniform struct
    emit(&mut body, 32, &[14, 2, 4]); // ptr Uniform u32
    emit(&mut body, 33, &[15, 2]); // fn() -> void
                                   // Variables
    emit(&mut body, 59, &[9, 20, 1]); // GlobalInvocationId
    emit(&mut body, 59, &[10, 21, 0]); // dst_vol
    emit(&mut body, 59, &[13, 22, 2]); // MipParams
                                       // Constants
    emit(&mut body, 43, &[4, 30, 0]); // 0u
    emit(&mut body, 43, &[4, 31, 1]); // 1u
    emit(&mut body, 43, &[4, 32, 2]); // 2u
    emit(&mut body, 43, &[4, 33, 3]); // 3u
    emit(&mut body, 43, &[4, 34, 24]); // 24u
    emit(&mut body, 43, &[4, 35, 17]); // 17u
    emit(&mut body, 43, &[4, 36, 28]); // 28u
    emit(&mut body, 43, &[4, 37, 31]); // 31u
    emit(&mut body, 43, &[4, 38, 55]); // 55u
    emit(&mut body, 43, &[4, 39, 41]); // 41u
    emit(&mut body, 43, &[4, 40, 180]); // 180u
    emit(&mut body, 43, &[4, 41, 30]); // 30u
    emit(&mut body, 43, &[5, 42, (1.0f32 / 255.0f32).to_bits()]);
    // Function CSWrite
    emit(&mut body, 54, &[2, 1, 0, 15]);
    emit(&mut body, 248, &[50]); // entry label
    emit(&mut body, 61, &[6, 51, 20]); // dtid
    emit(&mut body, 81, &[4, 52, 51, 0]); // dtid.x
    emit(&mut body, 81, &[4, 53, 51, 1]); // dtid.y
    emit(&mut body, 81, &[4, 54, 51, 2]); // dtid.z
                                          // Load mip_id, w, h, d
    emit(&mut body, 65, &[14, 55, 22, 30]);
    emit(&mut body, 61, &[4, 56, 55]); // mip_id
    emit(&mut body, 65, &[14, 57, 22, 31]);
    emit(&mut body, 61, &[4, 58, 57]); // w
    emit(&mut body, 65, &[14, 59, 22, 32]);
    emit(&mut body, 61, &[4, 60, 59]); // h
    emit(&mut body, 65, &[14, 61, 22, 33]);
    emit(&mut body, 61, &[4, 62, 61]); // d
                                       // Bounds check: x < w && y < h && z < d
    emit(&mut body, 176, &[3, 63, 52, 58]); // ULessThan x w
    emit(&mut body, 176, &[3, 64, 53, 60]); // ULessThan y h
    emit(&mut body, 176, &[3, 65, 54, 62]); // ULessThan z d
    emit(&mut body, 167, &[3, 66, 63, 64]); // LogicalAnd
    emit(&mut body, 167, &[3, 67, 66, 65]); // LogicalAnd
    emit(&mut body, 247, &[72, 0]); // SelectionMerge %72 None
    emit(&mut body, 250, &[67, 70, 72]); // BranchConditional
                                         // Write block %70
    emit(&mut body, 248, &[70]);
    // r = (x * 24 + mip * 17) / 255.0
    emit(&mut body, 132, &[4, 80, 52, 34]);
    emit(&mut body, 132, &[4, 81, 56, 35]);
    emit(&mut body, 128, &[4, 82, 80, 81]);
    emit(&mut body, 112, &[5, 83, 82]); // ConvertUToF
    emit(&mut body, 133, &[5, 84, 83, 42]);
    // g = (y * 28 + 31) / 255.0
    emit(&mut body, 132, &[4, 85, 53, 36]);
    emit(&mut body, 128, &[4, 86, 85, 37]);
    emit(&mut body, 112, &[5, 87, 86]);
    emit(&mut body, 133, &[5, 88, 87, 42]);
    // b = (z * 55 + mip * 41) / 255.0
    emit(&mut body, 132, &[4, 89, 54, 38]);
    emit(&mut body, 132, &[4, 90, 56, 39]);
    emit(&mut body, 128, &[4, 91, 89, 90]);
    emit(&mut body, 112, &[5, 92, 91]);
    emit(&mut body, 133, &[5, 93, 92, 42]);
    // a = (180 + mip * 30) / 255.0
    emit(&mut body, 132, &[4, 94, 56, 41]);
    emit(&mut body, 128, &[4, 95, 40, 94]);
    emit(&mut body, 112, &[5, 96, 95]);
    emit(&mut body, 133, &[5, 97, 96, 42]);
    // color = vec4(r, g, b, a)
    emit(&mut body, 80, &[7, 98, 84, 88, 93, 97]);
    emit(&mut body, 61, &[8, 99, 21]); // OpLoad image3D
    emit(&mut body, 99, &[99, 51, 98]); // OpImageWrite img dtid color
    emit(&mut body, 249, &[72]);
    // Merge block %72
    emit(&mut body, 248, &[72]);
    emit(&mut body, 253, &[]);
    emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("handcrafted RWTexture3D SPIR-V must be valid");
    header
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry375 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry375] {label}: adapter=`{}` vendor=0x{:04x} desc_idx={} partial={} uab={} rt_arr={} draw_ind_cnt={}",
        info.device_name,
        info.vendor_id,
        info.capabilities.descriptor_indexing,
        info.capabilities.partially_bound,
        info.capabilities.update_after_bind,
        info.capabilities.runtime_descriptor_array,
        info.draw_indirect_count,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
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

fn buf_spec(id: u64, size_bytes: u64) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload: true,
            is_readback: true,
        },
        placed_heap: None,
    }
}

fn storage_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn point_clamp_sampler(stages: u32, b: D3d12ExecShaderBindingSpec) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn texel_array_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    items: Vec<(u32, u64, u32, u64)>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::DescriptorArray(
            items
                .into_iter()
                .map(|(idx, resource_id, dxgi_format, size)| {
                    (
                        idx,
                        D3d12ExecResolvedBinding::TexelBuffer {
                            resource_id,
                            dxgi_format,
                            offset: 0,
                            size,
                        },
                    )
                })
                .collect(),
        ),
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

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback for resource {id}"))
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "unaligned u32 readback");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        input_elements: vec![],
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

fn check_interval_partition(base: u32, pairs: &[(u32, u32)], label: &str) {
    let total_delta: u32 = pairs.iter().map(|&(_, d)| d).sum();
    let mut intervals = pairs.to_vec();
    intervals.sort_by_key(|&(start, _)| start);
    let mut cursor = base;
    for (start, delta) in intervals {
        assert_eq!(
            start, cursor,
            "{label}: non-contiguous atomic interval (got start={start}, expected {cursor})"
        );
        cursor += delta;
    }
    assert_eq!(cursor, base + total_delta, "{label}: final cursor mismatch");
}

#[test]
fn entry375_texel_buffer_arrays_const_and_nonuniform_atomics_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) =
        try_create_executor("entry375_texel_buffer_arrays_const_and_nonuniform_atomics_gpu")
    else {
        return;
    };

    const HLSL: &str = r#"
Buffer<uint> src_tbuf[3] : register(t0);
RWBuffer<uint> dst_tbuf[2] : register(u0);
RWStructuredBuffer<uint> out_buf : register(u2);

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    uint c0 = src_tbuf[0].Load(tid);
    uint c1 = src_tbuf[1][tid];
    uint c2 = src_tbuf[2].Load(tid);

    uint dyn_idx = tid % 3;
    uint dyn_val = src_tbuf[NonUniformResourceIndex(dyn_idx)][tid];

    // Constant-indexed writes into dst_tbuf[0] and dst_tbuf[1].
    dst_tbuf[0][tid] = c0 + c1 + c2;
    dst_tbuf[1][tid] = dyn_val;

    // Dynamic NonUniformResourceIndex InterlockedAdd on slot 16 of each dst_tbuf.
    uint uav_idx = tid & 1;
    uint delta = tid + 1;
    uint prev = 0;
    InterlockedAdd(dst_tbuf[NonUniformResourceIndex(uav_idx)][16], delta, prev);

    // Record (prev, delta) so host verifies exact atomic interval partitioning.
    out_buf[tid * 2 + 0] = prev;
    out_buf[tid * 2 + 1] = delta;
}
"#;

    let mut cs = compile_hlsl_stage_opt("entry375_tbuf_arrays", HLSL, "CSMain", "cs_6_0");
    // NOTE: al-shader sm5_spirv.rs:1895 currently tags Buffer<T> arrays as kind=8 (TextureSrvArray);
    // al-rhi adaptively inspects OpTypeImage Dim=Buffer to bind UNIFORM_TEXEL_BUFFER.
    // NOTE: al-shader sm5_spirv.rs:2884-2954 also emits SampledImage/StorageImage array indexing
    // capabilities instead of Uniform/StorageTexelBuffer ones, and line 9520 omits NonUniform on
    // OpImageTexelPointer. Apply the missing capability + decoration here for strict drivers like
    // Mesa Lavapipe until al-shader is updated.
    cs.spirv = patch_texel_buffer_nonuniform_spirv(&cs.spirv);
    let b_src = find_binding_any(&cs.bindings, &[8, 12], 0);
    let b_dst = find_binding(&cs.bindings, 13, 0);
    let b_out = find_binding(&cs.bindings, 4, 2);

    let src0: Vec<u32> = (0..16u32).map(|i| 10 + i).collect();
    let src1: Vec<u32> = (0..16u32).map(|i| 200 + i * 2).collect();
    let src2: Vec<u32> = (0..16u32).map(|i| 5000 + i * 3).collect();
    let dst0_init = {
        let mut v = vec![0u32; 32];
        v[16] = 1000;
        v
    };
    let dst1_init = {
        let mut v = vec![0u32; 32];
        v[16] = 2000;
        v
    };
    let out_init = vec![0u32; 32];

    let src0_bytes = u32_slice_to_bytes(&src0);
    let src1_bytes = u32_slice_to_bytes(&src1);
    let src2_bytes = u32_slice_to_bytes(&src2);
    let dst0_bytes = u32_slice_to_bytes(&dst0_init);
    let dst1_bytes = u32_slice_to_bytes(&dst1_init);
    let out_bytes = u32_slice_to_bytes(&out_init);

    let resources = [
        buf_spec(1, src0_bytes.len() as u64),
        buf_spec(2, src1_bytes.len() as u64),
        buf_spec(3, src2_bytes.len() as u64),
        buf_spec(4, dst0_bytes.len() as u64),
        buf_spec(5, dst1_bytes.len() as u64),
        buf_spec(6, out_bytes.len() as u64),
    ];
    let uploads = [
        (1, src0_bytes.as_slice()),
        (2, src1_bytes.as_slice()),
        (3, src2_bytes.as_slice()),
        (4, dst0_bytes.as_slice()),
        (5, dst1_bytes.as_slice()),
        (6, out_bytes.as_slice()),
    ];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let cmds = [D3d12ExecCommand::Dispatch {
        pso_id: 100,
        bindings: vec![
            texel_array_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_src,
                vec![
                    (0, 1, DXGI_FORMAT_R32_UINT, src0_bytes.len() as u64),
                    (1, 2, DXGI_FORMAT_R32_UINT, src1_bytes.len() as u64),
                    (2, 3, DXGI_FORMAT_R32_UINT, src2_bytes.len() as u64),
                ],
            ),
            texel_array_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_dst,
                vec![
                    (0, 4, DXGI_FORMAT_R32_UINT, dst0_bytes.len() as u64),
                    (1, 5, DXGI_FORMAT_R32_UINT, dst1_bytes.len() as u64),
                ],
            ),
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_out, 6, out_bytes.len() as u64),
        ],
        x: 1,
        y: 1,
        z: 1,
    }];
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[
            (4, dst0_bytes.len()),
            (5, dst1_bytes.len()),
            (6, out_bytes.len()),
        ],
        &[],
        &[cmp_pso],
        &cmds,
        "entry375_tbuf_arrays",
    );

    let got_dst0 = bytes_to_u32_vec(find_readback(&readbacks, 4));
    let got_dst1 = bytes_to_u32_vec(find_readback(&readbacks, 5));
    let got_out = bytes_to_u32_vec(find_readback(&readbacks, 6));

    for tid in 0..16usize {
        let exp_sum = src0[tid] + src1[tid] + src2[tid];
        assert_eq!(got_dst0[tid], exp_sum, "dst_tbuf[0][{tid}] mismatch");
        let exp_dyn = match tid % 3 {
            0 => src0[tid],
            1 => src1[tid],
            _ => src2[tid],
        };
        assert_eq!(got_dst1[tid], exp_dyn, "dst_tbuf[1][{tid}] mismatch");
    }

    let mut even_pairs = Vec::new();
    let mut odd_pairs = Vec::new();
    for tid in 0..16usize {
        let pair = (got_out[tid * 2], got_out[tid * 2 + 1]);
        assert_eq!(pair.1, (tid + 1) as u32);
        if (tid & 1) == 0 {
            even_pairs.push(pair);
        } else {
            odd_pairs.push(pair);
        }
    }
    let even_sum: u32 = even_pairs.iter().map(|p| p.1).sum();
    let odd_sum: u32 = odd_pairs.iter().map(|p| p.1).sum();
    assert_eq!(got_dst0[16], 1000 + even_sum, "dst_tbuf[0][16] atomic sum");
    assert_eq!(got_dst1[16], 2000 + odd_sum, "dst_tbuf[1][16] atomic sum");
    check_interval_partition(1000, &even_pairs, "dst_tbuf[0][16]");
    check_interval_partition(2000, &odd_pairs, "dst_tbuf[1][16]");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry375_sparse_and_empty_texel_buffer_arrays_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) =
        try_create_executor("entry375_sparse_and_empty_texel_buffer_arrays_gpu")
    else {
        return;
    };

    const HLSL: &str = r#"
Buffer<uint> sparse_src[4] : register(t0);
Buffer<float4> sparse_vec[3] : register(t4);
RWBuffer<uint> sparse_dst[3] : register(u0);
cbuffer Params : register(b0) {
    uint do_write;
    uint sel_a;
    uint sel_c;
    uint sel_v;
    uint sel_d;
    uint pad0;
    uint pad1;
    uint pad2;
};

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    if (do_write != 0) {
        uint a = sparse_src[NonUniformResourceIndex(sel_a)][tid];
        uint c = sparse_src[NonUniformResourceIndex(sel_c)][tid];
        float4 v2 = sparse_vec[NonUniformResourceIndex(sel_v)].Load(tid);
        uint packed = (uint)(v2.x + v2.y * 10.0 + v2.z * 100.0 + v2.w * 1000.0);
        sparse_dst[NonUniformResourceIndex(sel_d)][tid] = a + c + packed;
    }
}
"#;

    let cs = compile_hlsl_stage_opt("entry375_sparse_tbuf", HLSL, "CSMain", "cs_6_0");
    let b_src = find_binding_any(&cs.bindings, &[8, 12], 0);
    let b_vec = find_binding_any(&cs.bindings, &[8, 12], 4);
    let b_dst = find_binding(&cs.bindings, 13, 0);
    let b_cb = find_binding(&cs.bindings, 0, 0);

    let src0: Vec<u32> = (0..8u32).map(|i| 100 + i).collect();
    let src2: Vec<u32> = (0..8u32).map(|i| 2000 + i * 5).collect();
    let mut vec2 = Vec::with_capacity(32);
    for i in 0..8u32 {
        vec2.extend_from_slice(&[i as f32, 2.0, 3.0, 4.0]);
    }
    let dst1_init = vec![0u32; 8];
    let cb_write = u32_slice_to_bytes(&[1, 0, 2, 2, 1, 0, 0, 0]);
    let cb_noop = u32_slice_to_bytes(&[0, 0, 2, 2, 1, 0, 0, 0]);

    let src0_bytes = u32_slice_to_bytes(&src0);
    let src2_bytes = u32_slice_to_bytes(&src2);
    let vec2_bytes = f32_slice_to_bytes(&vec2);
    let dst1_bytes = u32_slice_to_bytes(&dst1_init);

    let resources = [
        buf_spec(1, src0_bytes.len() as u64),
        buf_spec(2, src2_bytes.len() as u64),
        buf_spec(3, vec2_bytes.len() as u64),
        buf_spec(4, dst1_bytes.len() as u64),
        buf_spec(5, 256),
        buf_spec(6, 256),
    ];
    let uploads = [
        (1, src0_bytes.as_slice()),
        (2, src2_bytes.as_slice()),
        (3, vec2_bytes.as_slice()),
        (4, dst1_bytes.as_slice()),
        (5, cb_write.as_slice()),
        (6, cb_noop.as_slice()),
    ];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 101,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let cmds = [
        // Dispatch 1: sparse slots (leaving slots 1,3 of sparse_src, 0,1 of sparse_vec, 0,2 of sparse_dst unbound).
        D3d12ExecCommand::Dispatch {
            pso_id: 101,
            bindings: vec![
                texel_array_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    b_src,
                    vec![
                        (0, 1, DXGI_FORMAT_R32_UINT, src0_bytes.len() as u64),
                        (2, 2, DXGI_FORMAT_R32_UINT, src2_bytes.len() as u64),
                    ],
                ),
                texel_array_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    b_vec,
                    vec![(
                        2,
                        3,
                        DXGI_FORMAT_R32G32B32A32_FLOAT,
                        vec2_bytes.len() as u64,
                    )],
                ),
                texel_array_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    b_dst,
                    vec![(1, 4, DXGI_FORMAT_R32_UINT, dst1_bytes.len() as u64)],
                ),
                D3d12ExecBoundSlot {
                    spirv_binding: b_cb.spirv_binding,
                    kind: b_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 5,
                        offset: 0,
                        size: 32,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Dispatch 2: completely empty DescriptorArrays on a gated no-op dispatch.
        D3d12ExecCommand::Dispatch {
            pso_id: 101,
            bindings: vec![
                texel_array_slot(SHADER_STAGE_COMPUTE_BIT, b_src, vec![]),
                texel_array_slot(SHADER_STAGE_COMPUTE_BIT, b_vec, vec![]),
                texel_array_slot(SHADER_STAGE_COMPUTE_BIT, b_dst, vec![]),
                D3d12ExecBoundSlot {
                    spirv_binding: b_cb.spirv_binding,
                    kind: b_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 6,
                        offset: 0,
                        size: 32,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(4, dst1_bytes.len())],
        &[],
        &[cmp_pso],
        &cmds,
        "entry375_sparse_tbuf",
    );
    let got = bytes_to_u32_vec(find_readback(&readbacks, 4));
    for tid in 0..8usize {
        let exp_packed = tid as u32 + 20 + 300 + 4000;
        let exp = src0[tid] + src2[tid] + exp_packed;
        assert_eq!(got[tid], exp, "sparse_dst[1][{tid}] mismatch");
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry375_texture3d_uav_mip_slice_writes_and_srv_readback_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) =
        try_create_executor("entry375_texture3d_uav_mip_slice_writes_and_srv_readback_gpu")
    else {
        return;
    };

    // 8x8x4 volume with 3 mips:
    // mip 0: 8x8x4 = 256 voxels
    // mip 1: 4x4x2 = 32 voxels
    // mip 2: 2x2x1 = 4 voxels
    // CSWrite uses handcrafted SPIR-V 1.4 RWTexture3D (al-shader HLSL parser does not yet declare RWTexture3D),
    // while CSRead uses the full pure-Rust HLSL -> DXBC -> SPIR-V -> spv_opt pipeline for Texture3D<float4>.
    const READ_HLSL: &str = r#"
Texture3D<float4> src_vol : register(t0);
SamplerState pt_samp : register(s0);
RWStructuredBuffer<uint> out_buf : register(u0);
cbuffer ReadParams : register(b0) {
    uint mip_id;
    uint w;
    uint h;
    uint d;
    uint out_base;
    uint pad0;
    uint pad1;
    uint pad2;
};

uint pack_rgba8(float4 c) {
    uint r = (uint)round(saturate(c.r) * 255.0);
    uint g = (uint)round(saturate(c.g) * 255.0);
    uint b = (uint)round(saturate(c.b) * 255.0);
    uint a = (uint)round(saturate(c.a) * 255.0);
    return r | (g << 8) | (b << 16) | (a << 24);
}

[numthreads(8, 8, 4)]
void CSRead(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= w || dtid.y >= h || dtid.z >= d) return;
    uint linear_idx = out_base + (dtid.z * h + dtid.y) * w + dtid.x;
    out_buf[linear_idx] = pack_rgba8(src_vol.Load(int4(dtid.x, dtid.y, dtid.z, mip_id)));
    if (mip_id == 0 && dtid.x == 3 && dtid.y == 5 && dtid.z == 2) {
        out_buf[292] = pack_rgba8(src_vol.SampleLevel(pt_samp, float3(3.5 / 8.0, 5.5 / 8.0, 2.5 / 4.0), 0.0));
    } else if (mip_id == 1 && dtid.x == 2 && dtid.y == 1 && dtid.z == 1) {
        out_buf[293] = pack_rgba8(src_vol.SampleLevel(pt_samp, float3(2.5 / 4.0, 1.5 / 4.0, 1.5 / 2.0), 1.0));
    } else if (mip_id == 2 && dtid.x == 1 && dtid.y == 0 && dtid.z == 0) {
        out_buf[294] = pack_rgba8(src_vol.SampleLevel(pt_samp, float3(1.5 / 2.0, 0.5 / 2.0, 0.5 / 1.0), 2.0));
    }
}
"#;

    let cs_write_spirv = build_tex3d_write_spirv();
    let cs_write_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 10, // StorageImage (RWTexture3D)
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 0, // ConstantBuffer
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
    ];
    let cs_read = compile_hlsl_stage_opt("entry375_tex3d_read", READ_HLSL, "CSRead", "cs_6_0");
    let b_uav_vol = cs_write_bindings[0];
    let b_cb_mip = cs_write_bindings[1];
    let b_srv_vol = find_binding(&cs_read.bindings, 1, 0);
    let b_samp = find_binding(&cs_read.bindings, 3, 0);
    let b_cb_read = find_binding(&cs_read.bindings, 0, 0);
    let b_out = find_binding(&cs_read.bindings, 4, 0);

    let total_words = 256 + 32 + 4 + 3;
    let out_bytes_len = total_words * 4;
    let cb0 = u32_slice_to_bytes(&[0, 8, 8, 4]);
    let cb1 = u32_slice_to_bytes(&[1, 4, 4, 2]);
    let cb2 = u32_slice_to_bytes(&[2, 2, 2, 1]);
    let rcb0 = u32_slice_to_bytes(&[0, 8, 8, 4, 0, 0, 0, 0]);
    let rcb1 = u32_slice_to_bytes(&[1, 4, 4, 2, 256, 0, 0, 0]);
    let rcb2 = u32_slice_to_bytes(&[2, 2, 2, 1, 288, 0, 0, 0]);

    let resources = [
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4, // TEXTURE3D
                width: 8,
                height: 8,
                depth_or_array_size: 4,
                mip_levels: 3,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        buf_spec(2, out_bytes_len as u64),
        buf_spec(10, 256),
        buf_spec(11, 256),
        buf_spec(12, 256),
        buf_spec(20, 256),
        buf_spec(21, 256),
        buf_spec(22, 256),
    ];
    let uploads = [
        (10, cb0.as_slice()),
        (11, cb1.as_slice()),
        (12, cb2.as_slice()),
        (20, rcb0.as_slice()),
        (21, rcb1.as_slice()),
        (22, rcb2.as_slice()),
    ];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 200,
            cs_spirv: cs_write_spirv,
            bindings: cs_write_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: 201,
            cs_spirv: cs_read.spirv,
            bindings: cs_read.bindings.clone(),
        },
    ];
    let write_mip_cmd = |mip: u32, cb_id: u64| D3d12ExecCommand::Dispatch {
        pso_id: 200,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_uav_vol.spirv_binding,
                kind: b_uav_vol.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 1,
                    mip_slice: mip,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_cb_mip.spirv_binding,
                kind: b_cb_mip.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: 0,
                    size: 16,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    };
    let read_mip_cmd = |rcb_id: u64| D3d12ExecCommand::Dispatch {
        pso_id: 201,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_srv_vol.spirv_binding,
                kind: b_srv_vol.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: 1,
                    most_detailed_mip: 0,
                    mip_levels: 3,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            point_clamp_sampler(SHADER_STAGE_COMPUTE_BIT, b_samp),
            D3d12ExecBoundSlot {
                spirv_binding: b_cb_read.spirv_binding,
                kind: b_cb_read.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: rcb_id,
                    offset: 0,
                    size: 32,
                },
            },
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_out, 2, out_bytes_len as u64),
        ],
        x: 1,
        y: 1,
        z: 1,
    };
    let cmds = [
        write_mip_cmd(0, 10),
        write_mip_cmd(1, 11),
        write_mip_cmd(2, 12),
        read_mip_cmd(20),
        read_mip_cmd(21),
        read_mip_cmd(22),
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(2, out_bytes_len)],
        &[],
        &cmp_psos,
        &cmds,
        "entry375_texture3d_uav_mip_slices",
    );
    let got = bytes_to_u32_vec(find_readback(&readbacks, 2));

    let expected_voxel = |x: u32, y: u32, z: u32, mip: u32| -> u32 {
        let r = x * 24 + mip * 17;
        let g = y * 28 + 31;
        let b = z * 55 + mip * 41;
        let a = 180 + mip * 30;
        r | (g << 8) | (b << 16) | (a << 24)
    };
    let assert_rgba_close = |actual: u32, exp: u32, label: &str| {
        for ch in 0..4u32 {
            let av = ((actual >> (ch * 8)) & 0xff) as i32;
            let ev = ((exp >> (ch * 8)) & 0xff) as i32;
            assert!(
                (av - ev).abs() <= 1,
                "{label} ch={ch}: got {av}, expected {ev} (packed got=0x{actual:08x} exp=0x{exp:08x})"
            );
        }
    };

    let mut cur = 0usize;
    for z in 0..4u32 {
        for y in 0..8u32 {
            for x in 0..8u32 {
                assert_rgba_close(
                    got[cur],
                    expected_voxel(x, y, z, 0),
                    &format!("mip0 ({x},{y},{z})"),
                );
                cur += 1;
            }
        }
    }
    for z in 0..2u32 {
        for y in 0..4u32 {
            for x in 0..4u32 {
                assert_rgba_close(
                    got[cur],
                    expected_voxel(x, y, z, 1),
                    &format!("mip1 ({x},{y},{z})"),
                );
                cur += 1;
            }
        }
    }
    for y in 0..2u32 {
        for x in 0..2u32 {
            assert_rgba_close(
                got[cur],
                expected_voxel(x, y, 0, 2),
                &format!("mip2 ({x},{y},0)"),
            );
            cur += 1;
        }
    }
    assert_rgba_close(got[cur], expected_voxel(3, 5, 2, 0), "sample mip0");
    assert_rgba_close(got[cur + 1], expected_voxel(2, 1, 1, 1), "sample mip1");
    assert_rgba_close(got[cur + 2], expected_voxel(1, 0, 0, 2), "sample mip2");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry375_texture_cube_array_sampling_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) =
        try_create_executor("entry375_texture_cube_array_sampling_gpu")
    else {
        return;
    };

    const HLSL: &str = r#"
TextureCubeArray<float4> cubes : register(t0);
SamplerState pt_samp : register(s0);
RWStructuredBuffer<uint> out_buf : register(u0);

uint pack_rgba8(float4 c) {
    uint r = (uint)round(saturate(c.r) * 255.0);
    uint g = (uint)round(saturate(c.g) * 255.0);
    uint b = (uint)round(saturate(c.b) * 255.0);
    uint a = (uint)round(saturate(c.a) * 255.0);
    return r | (g << 8) | (b << 16) | (a << 24);
}

[numthreads(12, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint cube_idx = idx / 6;
    uint face = idx % 6;
    float3 dir = float3(1.0, 0.0, 0.0);
    if (face == 1) dir = float3(-1.0, 0.0, 0.0);
    else if (face == 2) dir = float3(0.0, 1.0, 0.0);
    else if (face == 3) dir = float3(0.0, -1.0, 0.0);
    else if (face == 4) dir = float3(0.0, 0.0, 1.0);
    else if (face == 5) dir = float3(0.0, 0.0, -1.0);
    float4 c = cubes.SampleLevel(pt_samp, float4(dir, (float)cube_idx), 0.0);
    out_buf[idx] = pack_rgba8(c);
}
"#;

    let cs = compile_hlsl_stage_opt("entry375_cubearray", HLSL, "CSMain", "cs_6_0");
    let b_cubes = find_binding(&cs.bindings, 1, 0);
    let b_samp = find_binding(&cs.bindings, 3, 0);
    let b_out = find_binding(&cs.bindings, 4, 0);

    // 12 faces (2 cubemaps x 6 faces), each 4x4 RGBA8 with 256-byte row pitch.
    let face_colors: [[u8; 4]; 12] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
        [180, 40, 20, 255],
        [40, 180, 20, 255],
        [20, 40, 180, 255],
        [200, 160, 40, 255],
        [160, 40, 200, 255],
        [40, 200, 160, 255],
    ];
    let row_pitch: usize = 256;
    let face_bytes: usize = row_pitch * 4;
    let mut upload_data = vec![0u8; face_bytes * 12];
    for (face, rgba) in face_colors.iter().enumerate() {
        for y in 0..4usize {
            for x in 0..4usize {
                let off = face * face_bytes + y * row_pitch + x * 4;
                upload_data[off..off + 4].copy_from_slice(rgba);
            }
        }
    }

    let mut resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEXTURE2D
                width: 4,
                height: 4,
                depth_or_array_size: 12,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        buf_spec(2, upload_data.len() as u64),
        buf_spec(3, 12 * 4),
    ];
    let _ = &mut resources;
    let uploads = [(2, upload_data.as_slice())];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 300,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let mut cmds = Vec::new();
    for face in 0..12u32 {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 1,
            dst_mip: 0,
            dst_array_slice: face,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 2,
            src_offset: (face as usize * face_bytes) as u64,
            row_pitch: row_pitch as u32,
            width: 4,
            height: 4,
            depth: 1,
        });
    }
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 300,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_cubes.spirv_binding,
                kind: b_cubes.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: 1,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 12,
                },
            },
            point_clamp_sampler(SHADER_STAGE_COMPUTE_BIT, b_samp),
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_out, 3, 12 * 4),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(3, 12 * 4)],
        &[],
        &[cmp_pso],
        &cmds,
        "entry375_texture_cube_array",
    );
    let got = bytes_to_u32_vec(find_readback(&readbacks, 3));
    let mut seen_colors = BTreeSet::new();
    for (idx, exp_rgba) in face_colors.iter().enumerate() {
        let exp = u32::from_le_bytes(*exp_rgba);
        assert_eq!(
            got[idx], exp,
            "cubearray face {idx} mismatch: got=0x{:08x} exp=0x{:08x}",
            got[idx], exp
        );
        seen_colors.insert(exp);
    }
    assert_eq!(seen_colors.len(), 12);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry375_execute_indirect_draw_indexed_count_and_dispatch_indirect_gpu() {
    let _guard = gpu_test_lock();
    let label = "entry375_execute_indirect_draw_indexed_count_and_dispatch_indirect_gpu";
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry375 skip] {label}: no Vulkan adapter ({e:?})");
            return;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry375] {label}: adapter=`{}` vendor=0x{:04x} draw_ind_cnt={}",
        info.device_name, info.vendor_id, info.draw_indirect_count
    );
    if !info.draw_indirect_count {
        eprintln!("[entry375 skip] adapter lacks draw_indirect_count");
        return;
    }
    let cache_dir = temp_cache_dir(label);
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");

    const SETUP_HLSL: &str = r#"
RWStructuredBuffer<uint> disp_args : register(u0);
RWStructuredBuffer<uint> draw_count : register(u1);

[numthreads(1, 1, 1)]
void CSSetup(uint3 dtid : SV_DispatchThreadID) {
    // Write real dispatch dims (4, 1, 1) at byte offset 64 (word 16).
    disp_args[16] = 4;
    disp_args[17] = 1;
    disp_args[18] = 1;
    // Write draw count = 2 at byte offset 16 (word 4).
    draw_count[4] = 2;
}
"#;

    const WORK_HLSL: &str = r#"
RWStructuredBuffer<uint> work_out : register(u0);

[numthreads(8, 1, 1)]
void CSWork(uint3 dtid : SV_DispatchThreadID) {
    work_out[dtid.x] = dtid.x + 100;
}
"#;

    // 4 quadrants of a 64x64 RT driven by StartInstanceLocation / SV_InstanceID.
    const VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float2 q_off = float2((iid & 1) != 0 ? 0.0 : -1.0, (iid & 2) != 0 ? -1.0 : 0.0);
    float2 local = float2(0.0, 0.0);
    if (vid == 1) local = float2(1.0, 0.0);
    else if (vid == 2) local = float2(0.0, 1.0);
    else if (vid == 3) local = float2(1.0, 1.0);
    VSOut o;
    o.pos = float4(q_off + local, 0.0, 1.0);
    if (iid == 0) o.col = float4(1.0, 0.0, 0.0, 1.0);
    else if (iid == 1) o.col = float4(0.0, 1.0, 0.0, 1.0);
    else if (iid == 2) o.col = float4(0.0, 0.0, 1.0, 1.0);
    else o.col = float4(1.0, 1.0, 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PSIn i) : SV_Target0 {
    return i.col;
}
"#;

    let cs_setup = compile_hlsl_stage_opt("entry375_ind_setup", SETUP_HLSL, "CSSetup", "cs_6_0");
    let cs_work = compile_hlsl_stage_opt("entry375_ind_work", WORK_HLSL, "CSWork", "cs_6_0");
    let vs = compile_hlsl_stage_opt("entry375_ind_vs", VS_HLSL, "VSMain", "vs_6_0");
    let ps = compile_hlsl_stage_opt("entry375_ind_ps", PS_HLSL, "PSMain", "ps_6_0");

    let b_setup_disp = find_binding(&cs_setup.bindings, 4, 0);
    let b_setup_cnt = find_binding(&cs_setup.bindings, 4, 1);
    let b_work_out = find_binding(&cs_work.bindings, 4, 0);

    // Seed bogus dispatch args at offset 0 so only arg_offset=64 produces exact 32 outputs.
    let mut disp_args_init = vec![0u32; 32];
    disp_args_init[0] = 2;
    disp_args_init[1] = 1;
    disp_args_init[2] = 1;
    // Seed draw count with 3 at offset 0 and 4 at offset 16 (setup overwrites offset 16 to 2).
    let mut cnt_init = vec![0u32; 16];
    cnt_init[0] = 3;
    cnt_init[4] = 4;

    // 4 DrawIndexedIndirect entries with 32-byte padded stride (8 u32 words each).
    // Layout: indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, pad[3].
    let mut draw_args = vec![0u32; 4 * 8];
    for i in 0..4u32 {
        let base = (i * 8) as usize;
        draw_args[base] = 6; // indexCount
        draw_args[base + 1] = 1; // instanceCount
        draw_args[base + 2] = 0; // firstIndex
        draw_args[base + 3] = 0; // vertexOffset
        draw_args[base + 4] = i; // firstInstance (StartInstanceLocation -> SV_InstanceID)
    }
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let work_out_init = vec![0u32; 64];

    let disp_args_bytes = u32_slice_to_bytes(&disp_args_init);
    let cnt_bytes = u32_slice_to_bytes(&cnt_init);
    let draw_args_bytes = u32_slice_to_bytes(&draw_args);
    let ib_bytes = u32_slice_to_bytes(&indices);
    let work_out_bytes = u32_slice_to_bytes(&work_out_init);

    let rt_w = 64u32;
    let rt_h = 64u32;
    let row_pitch = 256u32;
    let rt_readback_bytes = (row_pitch * rt_h) as usize;

    let resources = [
        buf_spec(1, disp_args_bytes.len() as u64),
        buf_spec(2, cnt_bytes.len() as u64),
        buf_spec(3, draw_args_bytes.len() as u64),
        buf_spec(4, ib_bytes.len() as u64),
        buf_spec(5, work_out_bytes.len() as u64),
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3,
                width: rt_w,
                height: rt_h,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        buf_spec(7, rt_readback_bytes as u64),
    ];
    let uploads = [
        (1, disp_args_bytes.as_slice()),
        (2, cnt_bytes.as_slice()),
        (3, draw_args_bytes.as_slice()),
        (4, ib_bytes.as_slice()),
        (5, work_out_bytes.as_slice()),
    ];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 400,
            cs_spirv: cs_setup.spirv,
            bindings: cs_setup.bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: 401,
            cs_spirv: cs_work.spirv,
            bindings: cs_work.bindings.clone(),
        },
    ];
    let gfx_bindings = merge_bindings(&[&vs.bindings, &ps.bindings]);
    let _ = (SHADER_STAGE_VERTEX_BIT, SHADER_STAGE_FRAGMENT_BIT);
    let gfx_pso = default_gfx_pso(402, vs, ps, gfx_bindings, DXGI_FORMAT_R8G8B8A8_UNORM);
    let cmds = [
        // 1. Setup compute shader writes indirect dispatch args at offset 64 and draw count=2 at offset 16.
        D3d12ExecCommand::Dispatch {
            pso_id: 400,
            bindings: vec![
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    b_setup_disp,
                    1,
                    disp_args_bytes.len() as u64,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    b_setup_cnt,
                    2,
                    cnt_bytes.len() as u64,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // 2. DispatchIndirect at non-zero arg_offset = 64 -> launches (4,1,1) * (8,1,1) = 32 threads.
        D3d12ExecCommand::DispatchIndirect {
            pso_id: 401,
            bindings: vec![storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_work_out,
                5,
                work_out_bytes.len() as u64,
            )],
            arg_buf_id: 1,
            arg_offset: 64,
        },
        // 3. Clear RT to opaque dark blue-gray (20, 20, 40, 255) and execute DrawIndexedIndirect with count=2.
        D3d12ExecCommand::ClearRtv {
            resource_id: 6,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [20.0 / 255.0, 20.0 / 255.0, 40.0 / 255.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(6, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetIndexBuffer(Some((4, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 402,
            bindings: vec![],
            arg_buf_id: 3,
            arg_offset: 0,
            count_buf_id: Some(2),
            count_offset: 16,
            max_count: 4,
            stride: 32,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 7,
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: 6,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(5, work_out_bytes.len()), (7, rt_readback_bytes)],
        &[gfx_pso],
        &cmp_psos,
        &cmds,
        "entry375_execute_indirect",
    );

    // Verify DispatchIndirect output: exactly 32 lanes written (100..131), remaining 32 stay 0.
    let got_work = bytes_to_u32_vec(find_readback(&readbacks, 5));
    for (i, &val) in got_work.iter().enumerate().take(32) {
        assert_eq!(val, 100 + i as u32, "work_out[{i}] mismatch");
    }
    for (i, &val) in got_work.iter().enumerate().skip(32).take(32) {
        assert_eq!(val, 0, "work_out[{i}] should remain 0");
    }

    // Verify DrawIndexedIndirect count=2 quadrants.
    // D3d12VkExecutor applies a negative-height viewport so D3D12 clip-space +Y is screen top (y=0).
    let rt_bytes = find_readback(&readbacks, 7);
    let px = |x: usize, y: usize| -> [u8; 4] {
        let off = y * row_pitch as usize + x * 4;
        [
            rt_bytes[off],
            rt_bytes[off + 1],
            rt_bytes[off + 2],
            rt_bytes[off + 3],
        ]
    };
    let q0 = px(16, 16); // NDC (-0.5, +0.5) -> instance 0 -> red
    let q1 = px(48, 16); // NDC (+0.5, +0.5) -> instance 1 -> green
    let q2 = px(16, 48); // NDC (-0.5, -0.5) -> instance 2 -> skipped (clear)
    let q3 = px(48, 48); // NDC (+0.5, -0.5) -> instance 3 -> skipped (clear)
    assert_eq!(q0, [255, 0, 0, 255], "quadrant 0 (drawn) mismatch");
    assert_eq!(q1, [0, 255, 0, 255], "quadrant 1 (drawn) mismatch");
    assert_eq!(q2, [20, 20, 40, 255], "quadrant 2 (count-culled) mismatch");
    assert_eq!(q3, [20, 20, 40, 255], "quadrant 3 (count-culled) mismatch");

    let _ = std::fs::remove_dir_all(&cache_dir);
}
