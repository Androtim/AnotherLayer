//! Vulkan descriptor set layouts, per-batch transient descriptor pool sizing,
//! sampler deduplication, fallback dummy resources, and descriptor writes.

use super::ffi::{
    d3d12_address_to_vk, d3d12_cmp_to_vk, dxgi_to_vk_image_format, vk_format_texel_bytes,
    VkBufferView, VkBufferViewCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutBindingFlagsCreateInfo,
    VkDescriptorSetLayoutCreateInfo, VkSampler, VkSamplerCreateInfo,
    VkSamplerCustomBorderColorCreateInfoEXT, VkWriteDescriptorSet,
    BINDLESS_DESCRIPTOR_ARRAY_CAPACITY, VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
    VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
    VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
    VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_FORMAT_R32_UINT,
    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
    VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
};
use super::memory::{GpuBufferRes, GpuImageRes};
use super::types::{D3d12ExecBoundSlot, D3d12ExecResolvedBinding, D3d12ExecShaderBindingSpec};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkCommandBuffer, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL, VK_SUCCESS, VK_WHOLE_SIZE,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::ptr;
use std::sync::Arc;

// Spec: VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-descriptorBindingUniformBufferUpdateAfterBind-03004
// Spec: VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-descriptorBindingUniformTexelBufferUpdateAfterBind-03006
// Spec: VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-descriptorBindingStorageTexelBufferUpdateAfterBind-03007
// Spec: VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-descriptorBindingStorageBufferUpdateAfterBind-03009
// Spec: VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-descriptorBindingStorageImageUpdateAfterBind-03008
#[allow(clippy::too_many_arguments)]
fn bindless_binding_flags(
    bindings: impl Iterator<Item = (u32, u32)>,
    any_bindless: bool,
    descriptor_indexing: bool,
    partially_bound: bool,
    uniform_buffer_update_after_bind: bool,
    sampled_image_update_after_bind: bool,
    storage_buffer_update_after_bind: bool,
    storage_image_update_after_bind: bool,
    uniform_texel_buffer_update_after_bind: bool,
    storage_texel_buffer_update_after_bind: bool,
) -> Vec<crate::vulkan::VkFlags> {
    if !any_bindless || !descriptor_indexing || !partially_bound {
        return Vec::new();
    }
    bindings
        .map(|(vk_ty, count)| {
            if count <= 1 {
                0
            } else {
                let mut f = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
                let allow_uab = if vk_ty == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER {
                    uniform_buffer_update_after_bind
                } else if vk_ty == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER {
                    storage_buffer_update_after_bind
                } else if vk_ty == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE {
                    storage_image_update_after_bind
                } else if vk_ty == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER {
                    uniform_texel_buffer_update_after_bind
                } else if vk_ty == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER {
                    storage_texel_buffer_update_after_bind
                } else {
                    sampled_image_update_after_bind
                };
                if allow_uab {
                    f |= VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
                }
                f
            }
        })
        .collect()
}

pub(super) const fn is_bindless_storage_image_spec(b: &D3d12ExecShaderBindingSpec) -> bool {
    b.kind == 10
        && b.register == 0
        && b.space == 0
        && b.spirv_binding == al_shader::SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SamplerKey {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias_bits: u32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub custom_border_bits: Option<[u32; 4]>,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
}

#[inline]
fn normalize_border_rgba(rgba: [f32; 4]) -> [f32; 4] {
    rgba.map(|v| if v.is_nan() || v == 0.0 { 0.0 } else { v })
}

#[inline]
fn resolve_sampler_border(
    uses_border: bool,
    border_color: u32,
    custom_border_rgba: Option<[f32; 4]>,
) -> (u32, Option<[u32; 4]>) {
    let fallback = if border_color <= 5 { border_color } else { 0 };
    let Some(raw) = custom_border_rgba else {
        return (fallback, None);
    };
    let c = normalize_border_rgba(raw);
    if c == [0.0, 0.0, 0.0, 0.0] {
        (0, None)
    } else if c == [0.0, 0.0, 0.0, 1.0] {
        (2, None)
    } else if c == [1.0, 1.0, 1.0, 1.0] {
        (4, None)
    } else if uses_border {
        (fallback, Some(c.map(f32::to_bits)))
    } else {
        (fallback, None)
    }
}

/// Sampled scalar element kind declared on a SPIR-V `OpTypeImage` storage image (`Sampled == 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub enum StorageImageScalarKind {
    Float,
    Uint,
    Sint,
    Uint64,
    Sint64,
}

/// Scans a SPIR-V module for Set 0 storage image variables (`Sampled == 2`) and records each
/// binding's expected scalar element kind so typeless Vulkan storage image views match the shader.
#[doc(hidden)]
pub fn extract_storage_image_kinds_into(
    spirv: &[u32],
    out: &mut BTreeMap<u32, StorageImageScalarKind>,
) {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return;
    }
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut int_info: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
    let mut float_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut img_sampled_ty: BTreeMap<u32, u32> = BTreeMap::new();
    let mut arr_elem: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: Vec<(u32, u32)> = Vec::new();
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        match op {
            71 if wc >= 4 => {
                // OpDecorate
                let target = spirv[idx + 1];
                let dec = spirv[idx + 2];
                if dec == 33 {
                    bindings.insert(target, spirv[idx + 3]);
                } else if dec == 34 {
                    dsets.insert(target, spirv[idx + 3]);
                }
            }
            21 if wc >= 4 => {
                // OpTypeInt: result, width, signedness
                int_info.insert(spirv[idx + 1], (spirv[idx + 2], spirv[idx + 3] != 0));
            }
            22 if wc >= 3 => {
                // OpTypeFloat
                float_types.insert(spirv[idx + 1]);
            }
            25 if wc >= 9 => {
                // OpTypeImage: result, sampled_ty, dim, depth, arrayed, ms, sampled, fmt
                if spirv[idx + 7] == 2 {
                    img_sampled_ty.insert(spirv[idx + 1], spirv[idx + 2]);
                }
            }
            28 | 29 if wc >= 3 => {
                // OpTypeArray / OpTypeRuntimeArray
                arr_elem.insert(spirv[idx + 1], spirv[idx + 2]);
            }
            32 if wc >= 4 => {
                // OpTypePointer
                ptr_pointee.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            59 if wc >= 4 => {
                // OpVariable
                vars.push((spirv[idx + 2], spirv[idx + 1]));
            }
            _ => {}
        }
        idx += wc;
    }
    for (var_id, ty_id) in vars {
        if dsets.get(&var_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        let Some(&binding) = bindings.get(&var_id) else {
            continue;
        };
        let mut cur_ty = ty_id;
        for _ in 0..4 {
            if let Some(&next) = ptr_pointee.get(&cur_ty).or_else(|| arr_elem.get(&cur_ty)) {
                cur_ty = next;
            } else {
                break;
            }
        }
        let Some(&sampled_ty) = img_sampled_ty.get(&cur_ty) else {
            continue;
        };
        let kind = if float_types.contains(&sampled_ty) {
            Some(StorageImageScalarKind::Float)
        } else if let Some(&(width, signed)) = int_info.get(&sampled_ty) {
            Some(match (width, signed) {
                (64, true) => StorageImageScalarKind::Sint64,
                (64, false) => StorageImageScalarKind::Uint64,
                (_, true) => StorageImageScalarKind::Sint,
                (_, false) => StorageImageScalarKind::Uint,
            })
        } else {
            None
        };
        if let Some(k) = kind {
            out.insert(binding, k);
        }
    }
}

/// Descriptor array length declared on a Set 0 SPIR-V resource variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub enum DescriptorArrayLen {
    Fixed(u32),
    Runtime,
}

impl DescriptorArrayLen {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Runtime, _) | (_, Self::Runtime) => Self::Runtime,
            (Self::Fixed(a), Self::Fixed(b)) => Self::Fixed(a.max(b)),
        }
    }
}

/// Scans a SPIR-V module for its `OpEntryPoint` name as a null-terminated `CString`.
///
/// Prefers an entry point matching `expected_exec_model` when supplied; otherwise falls back
/// to the first `OpEntryPoint` string, and finally `"main"` if the module is empty or malformed.
pub(super) fn extract_spirv_entry_point_name(
    spirv: &[u32],
    expected_exec_model: Option<u32>,
) -> std::ffi::CString {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return std::ffi::CString::from(c"main");
    }
    let mut first: Option<std::ffi::CString> = None;
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        // OpEntryPoint (15): [exec_model, entry_fn_id, name_words..., interface_ids...]
        if op == 15 && wc >= 4 {
            let model = spirv[idx + 1];
            let mut bytes = Vec::with_capacity((wc - 3) * 4);
            for &w in &spirv[idx + 3..idx + wc] {
                let le = w.to_le_bytes();
                if let Some(nul) = le.iter().position(|&b| b == 0) {
                    bytes.extend_from_slice(&le[..nul]);
                    break;
                }
                bytes.extend_from_slice(&le);
            }
            if !bytes.is_empty() {
                if let Ok(cs) = std::ffi::CString::new(bytes) {
                    if expected_exec_model == Some(model) {
                        return cs;
                    }
                    if first.is_none() {
                        first = Some(cs);
                    }
                }
            }
        }
        idx += wc;
    }
    first.unwrap_or_else(|| std::ffi::CString::from(c"main"))
}

/// Scans a SPIR-V module for Set 0 `OpTypeImage Dim=Buffer` bindings (scalar or array)
/// and records `spirv_binding -> is_storage_texel_buffer` (`true` for `Sampled=2`, `false` for
/// `Sampled=1`). This lets layout creation choose `UNIFORM_TEXEL_BUFFER` /
/// `STORAGE_TEXEL_BUFFER` directly from the SPIR-V declaration even when an upstream reflection
/// table tags a `Buffer<T> arr[N]` binding as `TextureSrvArray`.
pub(super) fn extract_texel_buffer_bindings_into(spirv: &[u32], out: &mut BTreeMap<u32, bool>) {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return;
    }
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut texel_imgs: BTreeMap<u32, bool> = BTreeMap::new();
    let mut array_elems: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        match op {
            71 if wc >= 4 => {
                let target = spirv[idx + 1];
                let dec = spirv[idx + 2];
                if dec == 33 {
                    bindings.insert(target, spirv[idx + 3]);
                } else if dec == 34 {
                    dsets.insert(target, spirv[idx + 3]);
                }
            }
            25 if wc >= 9 => {
                // OpTypeImage: result, sampled_type, dim, depth, arrayed, ms, sampled, format
                let res_id = spirv[idx + 1];
                let dim = spirv[idx + 3];
                let sampled = spirv[idx + 7];
                if dim == 5 && (sampled == 1 || sampled == 2) {
                    texel_imgs.insert(res_id, sampled == 2);
                }
            }
            28 if wc >= 4 => {
                array_elems.insert(spirv[idx + 1], spirv[idx + 2]);
            }
            29 if wc >= 3 => {
                array_elems.insert(spirv[idx + 1], spirv[idx + 2]);
            }
            32 if wc >= 4 => {
                ptr_pointee.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            59 if wc >= 4 => {
                vars.push((spirv[idx + 2], spirv[idx + 1], spirv[idx + 3]));
            }
            _ => {}
        }
        idx += wc;
    }
    for (var_id, ptr_ty_id, storage_class) in vars {
        if storage_class != 0 || dsets.get(&var_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        let Some(&binding) = bindings.get(&var_id) else {
            continue;
        };
        let Some(&val_ty) = ptr_pointee.get(&ptr_ty_id) else {
            continue;
        };
        let img_ty = array_elems.get(&val_ty).copied().unwrap_or(val_ty);
        if let Some(&is_storage) = texel_imgs.get(&img_ty) {
            out.entry(binding)
                .and_modify(|cur| *cur |= is_storage)
                .or_insert(is_storage);
        }
    }
}

/// Scans a SPIR-V module for Set 0 descriptor array variables (`OpTypeArray` or
/// `OpTypeRuntimeArray` directly pointed to by a `UniformConstant`, `Uniform`, or
/// `StorageBuffer` `OpVariable`) and records each logical binding's array length.
///
/// Crucially, this only unwraps the variable's outer `OpTypePointer` once, so an ordinary
/// `StructuredBuffer` whose block struct contains an `OpTypeRuntimeArray` is NOT mistaken for
/// a descriptor array.
#[doc(hidden)]
pub fn extract_descriptor_array_counts_into(
    spirv: &[u32],
    out: &mut BTreeMap<u32, DescriptorArrayLen>,
) {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return;
    }
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut int_widths: BTreeMap<u32, u32> = BTreeMap::new();
    let mut const_ints: BTreeMap<u32, u32> = BTreeMap::new();
    let mut fixed_arrays: BTreeMap<u32, u32> = BTreeMap::new();
    let mut runtime_arrays: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        match op {
            71 if wc >= 4 => {
                let target = spirv[idx + 1];
                let dec = spirv[idx + 2];
                if dec == 33 {
                    bindings.insert(target, spirv[idx + 3]);
                } else if dec == 34 {
                    dsets.insert(target, spirv[idx + 3]);
                }
            }
            21 if wc >= 4 => {
                // OpTypeInt: result, width, signedness
                int_widths.insert(spirv[idx + 1], spirv[idx + 2]);
            }
            43 if wc >= 4 => {
                // OpConstant: result_type, result, value...
                if let Some(&width) = int_widths.get(&spirv[idx + 1]) {
                    let val = if width <= 32 {
                        spirv[idx + 3]
                    } else if width == 64 && wc >= 5 {
                        let lo = u64::from(spirv[idx + 3]);
                        let hi = u64::from(spirv[idx + 4]);
                        lo.saturating_add(hi << 32).min(u32::MAX as u64) as u32
                    } else {
                        0
                    };
                    if val > 0 {
                        const_ints.insert(spirv[idx + 2], val);
                    }
                }
            }
            28 if wc >= 4 => {
                // OpTypeArray: result, element_type, length_const_id
                fixed_arrays.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            29 if wc >= 3 => {
                // OpTypeRuntimeArray: result, element_type
                runtime_arrays.insert(spirv[idx + 1]);
            }
            32 if wc >= 4 => {
                // OpTypePointer: result, storage_class, pointee_type
                ptr_pointee.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            59 if wc >= 4 => {
                // OpVariable: result_type, result, storage_class
                vars.push((spirv[idx + 2], spirv[idx + 1], spirv[idx + 3]));
            }
            _ => {}
        }
        idx += wc;
    }
    for (var_id, ptr_ty_id, storage_class) in vars {
        // UniformConstant (0), Uniform (2), StorageBuffer (12)
        if !matches!(storage_class, 0 | 2 | 12) {
            continue;
        }
        if dsets.get(&var_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        let Some(&binding) = bindings.get(&var_id) else {
            continue;
        };
        let Some(&val_ty) = ptr_pointee.get(&ptr_ty_id) else {
            continue;
        };
        let detected = if runtime_arrays.contains(&val_ty) {
            Some(DescriptorArrayLen::Runtime)
        } else if let Some(&len_id) = fixed_arrays.get(&val_ty) {
            const_ints
                .get(&len_id)
                .copied()
                .filter(|&n| n > 0)
                .map(DescriptorArrayLen::Fixed)
        } else {
            None
        };
        if let Some(len) = detected {
            out.entry(binding)
                .and_modify(|cur| *cur = cur.merge(len))
                .or_insert(len);
        }
    }
}

/// Validates that every descriptor `OpVariable` (`UniformConstant`, `Uniform`, `StorageBuffer`)
/// with a `Binding` decoration in `spirv` is declared in Set 0 of `declared_bindings`.
/// Returning `InvalidInput` here prevents Vulkan drivers (including Mesa Lavapipe) from reading
/// past `VkPipelineLayout` descriptor arrays during pipeline compilation.
#[doc(hidden)]
pub fn validate_spirv_declared_bindings(
    stage: &str,
    pso_id: u64,
    spirv: &[u32],
    declared_bindings: &[D3d12ExecShaderBindingSpec],
) -> Result<(), AlError> {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return Ok(());
    }
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut descriptor_vars: Vec<u32> = Vec::new();
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        match op {
            71 if wc >= 4 => {
                // OpDecorate
                let target = spirv[idx + 1];
                let dec = spirv[idx + 2];
                if dec == 33 {
                    bindings.insert(target, spirv[idx + 3]);
                } else if dec == 34 {
                    dsets.insert(target, spirv[idx + 3]);
                }
            }
            59 if wc >= 4 => {
                // OpVariable: result_ty, result_id, storage_class
                let storage_class = spirv[idx + 3];
                if matches!(storage_class, 0 | 2 | 12) {
                    descriptor_vars.push(spirv[idx + 2]);
                }
            }
            _ => {}
        }
        idx += wc;
    }
    for var_id in descriptor_vars {
        let Some(&binding) = bindings.get(&var_id) else {
            continue;
        };
        let set = dsets.get(&var_id).copied().unwrap_or(0);
        let declared = set == 0 && declared_bindings.iter().any(|b| b.spirv_binding == binding);
        if !declared {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {pso_id} {stage} shader declares descriptor (set={set}, binding={binding}) absent from pipeline layout"
                ),
            ));
        }
    }
    Ok(())
}

/// Validates declared Set 0 bindings and extracts descriptor array counts, texel buffer flags,
/// and storage image scalar kinds in a single SPIR-V scan to cut PSO setup overhead.
pub(super) fn scan_spirv_descriptor_meta(
    stage: &str,
    pso_id: u64,
    spirv: &[u32],
    declared_bindings: &[D3d12ExecShaderBindingSpec],
    array_counts_out: &mut BTreeMap<u32, DescriptorArrayLen>,
    texel_bindings_out: &mut BTreeMap<u32, bool>,
    storage_kinds_out: &mut BTreeMap<u32, StorageImageScalarKind>,
) -> Result<(), AlError> {
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return Ok(());
    }
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut int_info: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
    let mut float_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_ints: BTreeMap<u32, u32> = BTreeMap::new();
    let mut img_sampled_ty: BTreeMap<u32, u32> = BTreeMap::new();
    let mut texel_imgs: BTreeMap<u32, bool> = BTreeMap::new();
    let mut arr_elem: BTreeMap<u32, u32> = BTreeMap::new();
    let mut fixed_arrays: BTreeMap<u32, u32> = BTreeMap::new();
    let mut runtime_arrays: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut idx = 5usize;
    while idx < spirv.len() {
        let word0 = spirv[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > spirv.len() - idx {
            break;
        }
        match op {
            71 if wc >= 4 => {
                // OpDecorate
                let target = spirv[idx + 1];
                let dec = spirv[idx + 2];
                if dec == 33 {
                    bindings.insert(target, spirv[idx + 3]);
                } else if dec == 34 {
                    dsets.insert(target, spirv[idx + 3]);
                }
            }
            21 if wc >= 4 => {
                // OpTypeInt: result, width, signedness
                int_info.insert(spirv[idx + 1], (spirv[idx + 2], spirv[idx + 3] != 0));
            }
            22 if wc >= 3 => {
                // OpTypeFloat
                float_types.insert(spirv[idx + 1]);
            }
            43 if wc >= 4 => {
                // OpConstant: result_type, result, value...
                if let Some(&(width, _)) = int_info.get(&spirv[idx + 1]) {
                    let val = if width <= 32 {
                        spirv[idx + 3]
                    } else if width == 64 && wc >= 5 {
                        let lo = u64::from(spirv[idx + 3]);
                        let hi = u64::from(spirv[idx + 4]);
                        lo.saturating_add(hi << 32).min(u32::MAX as u64) as u32
                    } else {
                        0
                    };
                    if val > 0 {
                        const_ints.insert(spirv[idx + 2], val);
                    }
                }
            }
            25 if wc >= 9 => {
                // OpTypeImage: result, sampled_ty, dim, depth, arrayed, ms, sampled, fmt
                let res_id = spirv[idx + 1];
                let dim = spirv[idx + 3];
                let sampled = spirv[idx + 7];
                if sampled == 2 {
                    img_sampled_ty.insert(res_id, spirv[idx + 2]);
                }
                if dim == 5 && (sampled == 1 || sampled == 2) {
                    texel_imgs.insert(res_id, sampled == 2);
                }
            }
            28 if wc >= 4 => {
                // OpTypeArray: result, element_type, length_const_id
                arr_elem.insert(spirv[idx + 1], spirv[idx + 2]);
                fixed_arrays.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            29 if wc >= 3 => {
                // OpTypeRuntimeArray: result, element_type
                arr_elem.insert(spirv[idx + 1], spirv[idx + 2]);
                runtime_arrays.insert(spirv[idx + 1]);
            }
            32 if wc >= 4 => {
                // OpTypePointer: result, storage_class, pointee_type
                ptr_pointee.insert(spirv[idx + 1], spirv[idx + 3]);
            }
            59 if wc >= 4 => {
                // OpVariable: result_ty, result_id, storage_class
                let storage_class = spirv[idx + 3];
                if matches!(storage_class, 0 | 2 | 12) {
                    vars.push((spirv[idx + 2], spirv[idx + 1], storage_class));
                }
            }
            _ => {}
        }
        idx += wc;
    }
    for (var_id, ptr_ty_id, storage_class) in vars {
        let Some(&binding) = bindings.get(&var_id) else {
            continue;
        };
        let set = dsets.get(&var_id).copied().unwrap_or(0);
        let declared = set == 0 && declared_bindings.iter().any(|b| b.spirv_binding == binding);
        if !declared {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {pso_id} {stage} shader declares descriptor (set={set}, binding={binding}) absent from pipeline layout"
                ),
            ));
        }
        if let Some(&val_ty) = ptr_pointee.get(&ptr_ty_id) {
            let detected = if runtime_arrays.contains(&val_ty) {
                Some(DescriptorArrayLen::Runtime)
            } else if let Some(&len_id) = fixed_arrays.get(&val_ty) {
                const_ints
                    .get(&len_id)
                    .copied()
                    .filter(|&n| n > 0)
                    .map(DescriptorArrayLen::Fixed)
            } else {
                None
            };
            if let Some(len) = detected {
                array_counts_out
                    .entry(binding)
                    .and_modify(|cur| *cur = cur.merge(len))
                    .or_insert(len);
            }
            if storage_class == 0 {
                let img_ty = arr_elem.get(&val_ty).copied().unwrap_or(val_ty);
                if let Some(&is_storage) = texel_imgs.get(&img_ty) {
                    texel_bindings_out
                        .entry(binding)
                        .and_modify(|cur| *cur |= is_storage)
                        .or_insert(is_storage);
                }
            }
        }
        let mut cur_ty = ptr_ty_id;
        for _ in 0..4 {
            if let Some(&next) = ptr_pointee.get(&cur_ty).or_else(|| arr_elem.get(&cur_ty)) {
                cur_ty = next;
            } else {
                break;
            }
        }
        if let Some(&sampled_ty) = img_sampled_ty.get(&cur_ty) {
            let kind = if float_types.contains(&sampled_ty) {
                Some(StorageImageScalarKind::Float)
            } else if let Some(&(width, signed)) = int_info.get(&sampled_ty) {
                Some(match (width, signed) {
                    (64, true) => StorageImageScalarKind::Sint64,
                    (64, false) => StorageImageScalarKind::Uint64,
                    (_, true) => StorageImageScalarKind::Sint,
                    (_, false) => StorageImageScalarKind::Uint,
                })
            } else {
                None
            };
            if let Some(k) = kind {
                storage_kinds_out.insert(binding, k);
            }
        }
    }
    Ok(())
}

/// Returns the typed Vulkan `VkFormat` compatible with `expected_kind` when binding a typeless
/// mutable image as a storage UAV view, or `None` when the base image format already matches.
pub(super) fn storage_image_vk_format_override(
    dxgi_format: u32,
    is_mutable: bool,
    expected_kind: Option<StorageImageScalarKind>,
) -> Option<u32> {
    let kind = expected_kind?;
    if !is_mutable {
        return None;
    }
    match (dxgi_format, kind) {
        (1, StorageImageScalarKind::Float) => Some(109),
        (1, StorageImageScalarKind::Uint) => Some(107),
        (1, StorageImageScalarKind::Sint) => Some(108),
        (9, StorageImageScalarKind::Float) => Some(97),
        (9, StorageImageScalarKind::Uint) => Some(95),
        (9, StorageImageScalarKind::Sint) => Some(96),
        (15, StorageImageScalarKind::Float) => Some(103),
        (15, StorageImageScalarKind::Uint) => Some(101),
        (15, StorageImageScalarKind::Sint) => Some(102),
        (15..=18, StorageImageScalarKind::Uint64) => Some(crate::vulkan::VK_FORMAT_R64_UINT),
        (15..=18, StorageImageScalarKind::Sint64) => Some(crate::vulkan::VK_FORMAT_R64_SINT),
        (23, StorageImageScalarKind::Float) => Some(64),
        (23, StorageImageScalarKind::Uint) => Some(68),
        (27, StorageImageScalarKind::Float) => Some(37),
        (27, StorageImageScalarKind::Uint) => Some(41),
        (27, StorageImageScalarKind::Sint) => Some(42),
        (33, StorageImageScalarKind::Float) => Some(83),
        (33, StorageImageScalarKind::Uint) => Some(81),
        (33, StorageImageScalarKind::Sint) => Some(82),
        (39, StorageImageScalarKind::Float) => Some(100),
        (39, StorageImageScalarKind::Uint) => Some(98),
        (39, StorageImageScalarKind::Sint) => Some(99),
        (48, StorageImageScalarKind::Float) => Some(16),
        (48, StorageImageScalarKind::Uint) => Some(20),
        (48, StorageImageScalarKind::Sint) => Some(21),
        (53, StorageImageScalarKind::Float) => Some(76),
        (53, StorageImageScalarKind::Uint) => Some(74),
        (53, StorageImageScalarKind::Sint) => Some(75),
        (60, StorageImageScalarKind::Float) => Some(9),
        (60, StorageImageScalarKind::Uint) => Some(13),
        (60, StorageImageScalarKind::Sint) => Some(14),
        (90, StorageImageScalarKind::Float) => Some(44),
        _ => None,
    }
}

pub(super) struct CompiledPsoSetLayout {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
    /// `(logical_spirv_binding, vk_desc_type, vulkan_binding)` entries.
    pub binding_defs: Arc<[(u32, u32, u32)]>,
    pub descriptor_counts: [u32; 8], // [ubo, ssbo, sampled_image, sampler, storage_image, accel_struct, utb, stb]
    pub uses_update_after_bind: bool,
    pub uses_push_descriptor: bool,
    /// Present only when sparse/high virtual SPIR-V bindings (`>= 1024`) were compacted to `0..N`.
    pub binding_remap: BTreeMap<u32, u32>,
    /// Expected scalar element kind for each `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` logical binding.
    pub storage_image_kinds: Arc<BTreeMap<u32, StorageImageScalarKind>>,
    /// Declared descriptor array lengths (`count > 1`) keyed by logical SPIR-V binding.
    pub binding_counts: Arc<BTreeMap<u32, u32>>,
}

#[repr(C)]
pub(super) struct VkWriteDescriptorSetAccelerationStructureKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub acceleration_structure_count: u32,
    pub p_acceleration_structures: *const u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ResolvedDescInfo {
    Buffer {
        buffer: u64,
        offset: u64,
        range: u64,
    },
    Image {
        sampler: u64,
        image_view: u64,
        image_layout: u32,
    },
    TexelBuf(u64),
    Accel(u64),
}

impl ResolvedDescInfo {
    #[allow(non_snake_case)]
    const fn Buf(b: VkDescriptorBufferInfo) -> Self {
        Self::Buffer {
            buffer: b.buffer,
            offset: b.offset,
            range: b.range,
        }
    }

    #[allow(non_snake_case)]
    const fn Img(i: VkDescriptorImageInfo) -> Self {
        Self::Image {
            sampler: i.sampler,
            image_view: i.image_view,
            image_layout: i.image_layout,
        }
    }
}

#[derive(Default)]
pub(super) struct DescriptorWriteScratch {
    pub infos: Vec<(u32, u32, u32, ResolvedDescInfo)>,
    pub buf_infos: Vec<VkDescriptorBufferInfo>,
    pub img_infos: Vec<VkDescriptorImageInfo>,
    pub texel_bufs: Vec<VkBufferView>,
    pub accel_handles: Vec<u64>,
    pub accel_writes: Vec<VkWriteDescriptorSetAccelerationStructureKHR>,
    pub writes: Vec<VkWriteDescriptorSet>,
}

impl DescriptorWriteScratch {
    pub(super) fn clear(&mut self) {
        self.infos.clear();
        self.buf_infos.clear();
        self.img_infos.clear();
        self.texel_bufs.clear();
        self.accel_handles.clear();
        self.accel_writes.clear();
        self.writes.clear();
    }
}

#[derive(Default)]
pub(super) struct BatchDsetCache {
    arena: Vec<(u32, u32, u32, ResolvedDescInfo)>,
    buckets: HashMap<u64, Vec<(VkDescriptorSetLayout, usize, usize, VkDescriptorSet)>>,
}

impl BatchDsetCache {
    pub(super) fn clear(&mut self) {
        self.arena.clear();
        self.buckets.clear();
    }

    fn hash_key(
        set_layout: VkDescriptorSetLayout,
        infos: &[(u32, u32, u32, ResolvedDescInfo)],
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        set_layout.hash(&mut FnvHasher(&mut h));
        for entry in infos {
            entry.hash(&mut FnvHasher(&mut h));
        }
        h
    }

    pub(super) fn lookup(
        &self,
        set_layout: VkDescriptorSetLayout,
        infos: &[(u32, u32, u32, ResolvedDescInfo)],
    ) -> Option<VkDescriptorSet> {
        let hash = Self::hash_key(set_layout, infos);
        let bucket = self.buckets.get(&hash)?;
        for &(sl, start, end, dset) in bucket {
            if sl == set_layout && self.arena.get(start..end) == Some(infos) {
                return Some(dset);
            }
        }
        None
    }

    pub(super) fn insert(
        &mut self,
        set_layout: VkDescriptorSetLayout,
        infos: &[(u32, u32, u32, ResolvedDescInfo)],
        dset: VkDescriptorSet,
    ) {
        let hash = Self::hash_key(set_layout, infos);
        let start = self.arena.len();
        self.arena.extend_from_slice(infos);
        let end = self.arena.len();
        self.buckets
            .entry(hash)
            .or_default()
            .push((set_layout, start, end, dset));
    }
}

struct FnvHasher<'a>(&'a mut u64);
impl Hasher for FnvHasher<'_> {
    fn finish(&self) -> u64 {
        *self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            *self.0 ^= u64::from(b);
            *self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl CompiledPsoSetLayout {
    pub(super) fn remap_spirv<'a>(&self, words: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if self.binding_remap.is_empty() {
            std::borrow::Cow::Borrowed(words)
        } else {
            let mut out = words.to_vec();
            al_shader::transform_spirv_bindings(&mut out, |b| {
                self.binding_remap.get(&b).copied().unwrap_or(b)
            });
            std::borrow::Cow::Owned(out)
        }
    }
}

/// Maximum overflow descriptor pool chunks grown inside a single submitted batch.
const MAX_OVERFLOW_DESC_POOLS_PER_BATCH: usize = 16;

/// Tracks the active descriptor pool and any overflow chunks grown on
/// `VK_ERROR_OUT_OF_POOL_MEMORY` or `VK_ERROR_FRAGMENTED_POOL` during one batch.
pub(super) struct BatchDescPoolState {
    pub active_pool: VkDescriptorPool,
    pub overflow_pools: Vec<VkDescriptorPool>,
    pub budget: BatchDescriptorPoolBudget,
}

impl BatchDescPoolState {
    pub(super) fn new(active_pool: VkDescriptorPool, budget: BatchDescriptorPoolBudget) -> Self {
        Self {
            active_pool,
            overflow_pools: Vec::new(),
            budget,
        }
    }

    pub(super) fn destroy_all(
        &mut self,
        dev: crate::vulkan::VkDevice,
        destroy_fn: super::ffi::FnDestroyDescriptorPool,
    ) {
        if self.active_pool != VK_NULL_HANDLE {
            unsafe {
                destroy_fn(dev, self.active_pool, ptr::null());
            }
            self.active_pool = VK_NULL_HANDLE;
        }
        for ov in self.overflow_pools.drain(..) {
            unsafe {
                destroy_fn(dev, ov, ptr::null());
            }
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct BatchDescriptorPoolBudget {
    pub set_count: u32,
    pub ubo_cnt: u32,
    pub ssbo_cnt: u32,
    pub img_cnt: u32,
    pub samp_cnt: u32,
    pub storage_img_cnt: u32,
    pub as_cnt: u32,
    pub utb_cnt: u32,
    pub stb_cnt: u32,
    pub needs_update_after_bind: bool,
}

impl BatchDescriptorPoolBudget {
    pub(super) fn add_layout(&mut self, descriptor_counts: [u32; 8], uses_update_after_bind: bool) {
        if descriptor_counts.iter().any(|&c| c > 0) {
            self.set_count = self.set_count.saturating_add(1);
            self.ubo_cnt = self.ubo_cnt.saturating_add(descriptor_counts[0]);
            self.ssbo_cnt = self.ssbo_cnt.saturating_add(descriptor_counts[1]);
            self.img_cnt = self.img_cnt.saturating_add(descriptor_counts[2]);
            self.samp_cnt = self.samp_cnt.saturating_add(descriptor_counts[3]);
            self.storage_img_cnt = self.storage_img_cnt.saturating_add(descriptor_counts[4]);
            self.as_cnt = self.as_cnt.saturating_add(descriptor_counts[5]);
            self.utb_cnt = self.utb_cnt.saturating_add(descriptor_counts[6]);
            self.stb_cnt = self.stb_cnt.saturating_add(descriptor_counts[7]);
            self.needs_update_after_bind |= uses_update_after_bind;
        }
    }

    pub(super) fn add_fallback_slots(&mut self, slots: &[D3d12ExecBoundSlot]) {
        self.set_count = self.set_count.saturating_add(1);
        for s in slots {
            match s.kind {
                0 if matches!(s.payload, D3d12ExecResolvedBinding::DescriptorArray(_)) => {
                    self.needs_update_after_bind = true;
                    self.ubo_cnt = self
                        .ubo_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                0 => self.ubo_cnt = self.ubo_cnt.saturating_add(1),
                1 => self.img_cnt = self.img_cnt.saturating_add(1),
                2 | 4 | 9 => self.ssbo_cnt = self.ssbo_cnt.saturating_add(1),
                10 if s.spirv_binding == al_shader::SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY
                    || matches!(s.payload, D3d12ExecResolvedBinding::DescriptorArray(_)) =>
                {
                    self.needs_update_after_bind = true;
                    self.storage_img_cnt = self
                        .storage_img_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                10 => self.storage_img_cnt = self.storage_img_cnt.saturating_add(1),
                11 => self.as_cnt = self.as_cnt.saturating_add(1),
                12 if matches!(s.payload, D3d12ExecResolvedBinding::DescriptorArray(_)) => {
                    self.needs_update_after_bind = true;
                    self.utb_cnt = self
                        .utb_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                13 if matches!(s.payload, D3d12ExecResolvedBinding::DescriptorArray(_)) => {
                    self.needs_update_after_bind = true;
                    self.stb_cnt = self
                        .stb_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                12 => self.utb_cnt = self.utb_cnt.saturating_add(1),
                13 => self.stb_cnt = self.stb_cnt.saturating_add(1),
                5 | 8 => {
                    self.needs_update_after_bind = true;
                    self.img_cnt = self
                        .img_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                6 => {
                    self.needs_update_after_bind = true;
                    self.ssbo_cnt = self
                        .ssbo_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                7 => {
                    self.needs_update_after_bind = true;
                    self.samp_cnt = self
                        .samp_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                _ => self.samp_cnt = self.samp_cnt.saturating_add(1),
            }
        }
    }
}

fn visit_bound_payloads(
    bindings: &[D3d12ExecBoundSlot],
    mut f: impl FnMut(&D3d12ExecResolvedBinding),
) {
    fn visit(payload: &D3d12ExecResolvedBinding, f: &mut impl FnMut(&D3d12ExecResolvedBinding)) {
        match payload {
            D3d12ExecResolvedBinding::DescriptorArray(items) => {
                for (_, sub) in items {
                    visit(sub, f);
                }
            }
            other => f(other),
        }
    }
    for slot in bindings {
        visit(&slot.payload, &mut f);
    }
}

pub(super) fn for_each_srv_texture_id(bindings: &[D3d12ExecBoundSlot], mut f: impl FnMut(u64)) {
    visit_bound_payloads(bindings, |payload| {
        if let D3d12ExecResolvedBinding::TextureSrv { resource_id, .. } = payload {
            f(*resource_id);
        }
    });
}

pub(super) fn for_each_storage_image_id(bindings: &[D3d12ExecBoundSlot], mut f: impl FnMut(u64)) {
    visit_bound_payloads(bindings, |payload| {
        if let D3d12ExecResolvedBinding::StorageImage { resource_id, .. } = payload {
            f(*resource_id);
        }
    });
}

fn resolved_binding_eq(a: &D3d12ExecResolvedBinding, b: &D3d12ExecResolvedBinding) -> bool {
    match (a, b) {
        (
            D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: r1,
                offset: o1,
                size: s1,
            },
            D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: r2,
                offset: o2,
                size: s2,
            },
        )
        | (
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: r1,
                offset: o1,
                size: s1,
            },
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: r2,
                offset: o2,
                size: s2,
            },
        ) => r1 == r2 && o1 == o2 && s1 == s2,
        (
            D3d12ExecResolvedBinding::InlineConstants { words: w1 },
            D3d12ExecResolvedBinding::InlineConstants { words: w2 },
        ) => w1 == w2,
        (
            D3d12ExecResolvedBinding::TextureSrv {
                resource_id: r1,
                most_detailed_mip: m1,
                mip_levels: l1,
                dxgi_format: f1,
                view_dimension: d1,
                shader_4_component_mapping: c1,
                first_array_slice: a1,
                array_size: z1,
            },
            D3d12ExecResolvedBinding::TextureSrv {
                resource_id: r2,
                most_detailed_mip: m2,
                mip_levels: l2,
                dxgi_format: f2,
                view_dimension: d2,
                shader_4_component_mapping: c2,
                first_array_slice: a2,
                array_size: z2,
            },
        ) => {
            r1 == r2
                && m1 == m2
                && l1 == l2
                && f1 == f2
                && d1 == d2
                && c1 == c2
                && a1 == a2
                && z1 == z2
        }
        (
            D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: r1,
                dxgi_format: f1,
                offset: o1,
                size: s1,
            },
            D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: r2,
                dxgi_format: f2,
                offset: o2,
                size: s2,
            },
        ) => r1 == r2 && f1 == f2 && o1 == o2 && s1 == s2,
        (
            D3d12ExecResolvedBinding::StorageImage {
                resource_id: r1,
                mip_slice: m1,
                first_array_slice: f1,
                array_size: a1,
                view_dimension: v1,
            },
            D3d12ExecResolvedBinding::StorageImage {
                resource_id: r2,
                mip_slice: m2,
                first_array_slice: f2,
                array_size: a2,
                view_dimension: v2,
            },
        ) => r1 == r2 && m1 == m2 && f1 == f2 && a1 == a2 && v1 == v2,
        (
            D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: r1,
                offset: o1,
            },
            D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: r2,
                offset: o2,
            },
        ) => r1 == r2 && o1 == o2,
        (
            D3d12ExecResolvedBinding::Sampler {
                filter: f1,
                address_u: u1,
                address_v: v1,
                address_w: w1,
                mip_lod_bias: b1,
                max_anisotropy: a1,
                comparison_func: c1,
                border_color: bc1,
                custom_border_rgba: cb1,
                min_lod: mn1,
                max_lod: mx1,
            },
            D3d12ExecResolvedBinding::Sampler {
                filter: f2,
                address_u: u2,
                address_v: v2,
                address_w: w2,
                mip_lod_bias: b2,
                max_anisotropy: a2,
                comparison_func: c2,
                border_color: bc2,
                custom_border_rgba: cb2,
                min_lod: mn2,
                max_lod: mx2,
            },
        ) => {
            f1 == f2
                && u1 == u2
                && v1 == v2
                && w1 == w2
                && b1.to_bits() == b2.to_bits()
                && a1 == a2
                && c1 == c2
                && bc1 == bc2
                && cb1.map(|x| x.map(f32::to_bits)) == cb2.map(|x| x.map(f32::to_bits))
                && mn1.to_bits() == mn2.to_bits()
                && mx1.to_bits() == mx2.to_bits()
        }
        (
            D3d12ExecResolvedBinding::DescriptorArray(v1),
            D3d12ExecResolvedBinding::DescriptorArray(v2),
        ) => {
            v1.len() == v2.len()
                && v1
                    .iter()
                    .zip(v2.iter())
                    .all(|((i1, p1), (i2, p2))| i1 == i2 && resolved_binding_eq(p1, p2))
        }
        _ => false,
    }
}

pub(super) fn bound_slots_eq(a: &[D3d12ExecBoundSlot], b: &[D3d12ExecBoundSlot]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(sa, sb)| {
            sa.spirv_binding == sb.spirv_binding
                && sa.kind == sb.kind
                && sa.stages == sb.stages
                && resolved_binding_eq(&sa.payload, &sb.payload)
        })
}

#[inline]
pub(super) fn descriptors_match_cached<'cmd>(
    last_desc_key: &Option<(VkPipelineLayout, &'cmd [D3d12ExecBoundSlot])>,
    pipe_layout: VkPipelineLayout,
    provided: &'cmd [D3d12ExecBoundSlot],
) -> bool {
    last_desc_key.is_some_and(|(cached_pl, cached_slots)| {
        cached_pl == pipe_layout && bound_slots_eq(cached_slots, provided)
    })
}

pub(super) fn for_each_srv_and_uav_buffer_ids(
    bindings: &[D3d12ExecBoundSlot],
    mut f: impl FnMut(u64, bool),
) {
    fn visit(payload: &D3d12ExecResolvedBinding, is_uav_slot: bool, f: &mut impl FnMut(u64, bool)) {
        match payload {
            D3d12ExecResolvedBinding::DescriptorArray(items) => {
                for (_, sub) in items {
                    visit(sub, is_uav_slot, f);
                }
            }
            D3d12ExecResolvedBinding::UniformBuffer { resource_id, .. } => f(*resource_id, false),
            D3d12ExecResolvedBinding::StorageBuffer { resource_id, .. }
            | D3d12ExecResolvedBinding::TexelBuffer { resource_id, .. } => {
                f(*resource_id, is_uav_slot)
            }
            _ => {}
        }
    }
    for slot in bindings {
        let is_uav = matches!(slot.kind, 4 | 9 | 13);
        visit(&slot.payload, is_uav, &mut f);
    }
}

/// Normalizes sampler LOD bias, anisotropy enable/factor, and min/max LOD clamps against
/// Vulkan physical device limits so non-finite or out-of-range D3D12 values never trigger
/// `vkCreateSampler` validation failures or duplicate sampler cache entries.
#[allow(clippy::too_many_arguments)]
pub(super) fn sanitize_sampler_lod_and_aniso(
    filter: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    min_lod: f32,
    max_lod: f32,
    sampler_anisotropy_supported: bool,
    max_sampler_anisotropy: f32,
    max_sampler_lod_bias: f32,
) -> (f32, u32, f32, f32, f32) {
    let norm_zero = |v: f32| if v == 0.0 { 0.0 } else { v };
    let bias_limit = if max_sampler_lod_bias.is_finite() && max_sampler_lod_bias >= 0.0 {
        max_sampler_lod_bias
    } else {
        0.0
    };
    let eff_bias = if mip_lod_bias.is_finite() {
        norm_zero(mip_lod_bias.clamp(-bias_limit, bias_limit))
    } else {
        0.0
    };
    let eff_aniso_enable =
        u32::from(sampler_anisotropy_supported && (filter & 0x40) != 0 && max_anisotropy > 1);
    let aniso_limit = if max_sampler_anisotropy.is_finite() && max_sampler_anisotropy >= 1.0 {
        max_sampler_anisotropy.min(16.0)
    } else {
        1.0
    };
    let eff_max_aniso = if eff_aniso_enable != 0 {
        (max_anisotropy as f32).clamp(1.0, aniso_limit)
    } else {
        1.0
    };
    let eff_min_lod = if min_lod.is_nan() {
        0.0
    } else {
        norm_zero(min_lod.clamp(0.0, 1000.0))
    };
    let eff_max_lod = if max_lod.is_nan() {
        1000.0
    } else {
        norm_zero(max_lod.clamp(eff_min_lod, 1000.0))
    };
    (
        eff_bias,
        eff_aniso_enable,
        eff_max_aniso,
        eff_min_lod,
        eff_max_lod,
    )
}

impl D3d12VkExecutor {
    pub(super) fn init_fallbacks(&mut self) -> Result<(), AlError> {
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | super::ffi::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
            | super::ffi::VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) = self
            .vk_dev
            .create_buffer_with_memory(256, usage, props, props)?;
        self.dummy_buf = Some(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            memory_size: 256,
            owns_memory: true,
            size_bytes: 256,
            host_visible: true,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });

        let img_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let mut img_res = self.create_fallback_image_1x1(img_usage)?;
        let storage_usage = VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let mut storage_img_res = self.create_fallback_image_1x1(storage_usage)?;
        let cmd = self.vk_dev.alloc_and_begin_cmd()?;
        let mut vb = 0usize;
        self.transition_image_layout(
            cmd,
            &mut img_res,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            &mut vb,
        );
        self.transition_image_layout(cmd, &mut storage_img_res, VK_IMAGE_LAYOUT_GENERAL, &mut vb);
        self.vk_dev.submit_and_wait(cmd)?;
        self.dummy_tex = Some(img_res);
        self.dummy_storage_tex = Some(storage_img_res);

        self.default_sampler = self.get_or_create_sampler(&D3d12ExecResolvedBinding::Sampler {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        })?;
        Ok(())
    }

    fn create_fallback_image_1x1(&mut self, img_usage: u32) -> Result<GpuImageRes, AlError> {
        let (img, img_mem) = self.vk_dev.create_image_2d_with_mips_and_format(
            1,
            1,
            1,
            VK_FORMAT_R8G8B8A8_UNORM,
            img_usage,
        )?;
        let mut img_res = GpuImageRes {
            image: img,
            memory: img_mem,
            memory_offset: 0,
            memory_size: 0,
            owns_memory: true,
            image_type: crate::vulkan::VK_IMAGE_TYPE_2D,
            vk_format: VK_FORMAT_R8G8B8A8_UNORM,
            dxgi_format: 28,
            width: 1,
            height: 1,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            sample_count: 1,
            is_depth: false,
            is_rtv: false,
            has_storage_usage: (img_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0,
            has_fsr_attachment_usage: false,
            is_sparse: false,
            is_mutable: false,
            is_exclusive: false,
            owner_queue_family: None,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            subresource_layouts: Vec::new(),
            views: super::FxHashMap::default(),
        };
        self.get_or_create_view(&mut img_res, 0, 1)?;
        Ok(img_res)
    }

    pub(super) fn get_or_create_sampler(
        &mut self,
        samp: &D3d12ExecResolvedBinding,
    ) -> Result<VkSampler, AlError> {
        let D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias,
            max_anisotropy,
            comparison_func,
            border_color,
            custom_border_rgba,
            min_lod,
            max_lod,
        } = *samp
        else {
            return Ok(self.default_sampler);
        };
        let uses_border = address_u == 4 || address_v == 4 || address_w == 4;
        let (eff_border_color, norm_custom_bits) =
            resolve_sampler_border(uses_border, border_color, custom_border_rgba);
        let can_custom = self.vk_dev.adapter_info().custom_border_color;
        let (eff_bias, aniso_enable, eff_max_aniso, eff_min_lod, eff_max_lod) =
            sanitize_sampler_lod_and_aniso(
                filter,
                mip_lod_bias,
                max_anisotropy,
                min_lod,
                max_lod,
                self.vk_dev.supports_sampler_anisotropy(),
                self.vk_dev.max_sampler_anisotropy(),
                self.vk_dev.max_sampler_lod_bias(),
            );
        let mut key = SamplerKey {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias_bits: eff_bias.to_bits(),
            max_anisotropy: if aniso_enable != 0 {
                eff_max_aniso as u32
            } else {
                1
            },
            comparison_func,
            border_color: eff_border_color,
            custom_border_bits: if can_custom { norm_custom_bits } else { None },
            min_lod_bits: eff_min_lod.to_bits(),
            max_lod_bits: eff_max_lod.to_bits(),
        };
        if let Some(&s) = self.samplers.get(&key) {
            return Ok(s);
        }
        if key.custom_border_bits.is_some()
            && self.custom_border_sampler_count
                >= self.vk_dev.adapter_info().max_custom_border_color_samplers
        {
            key.custom_border_bits = None;
            if let Some(&s) = self.samplers.get(&key) {
                return Ok(s);
            }
        }
        let mipmap_mode = u32::from((filter & 0x1) != 0);
        let mag_filter = u32::from(((filter >> 2) & 0x3) != 0);
        let min_filter = u32::from(((filter >> 4) & 0x3) != 0);
        let compare_enable = u32::from((filter & 0x80) != 0 && comparison_func != 0);
        let custom_info = key.custom_border_bits.map(|bits| {
            VkSamplerCustomBorderColorCreateInfoEXT {
                s_type: VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
                p_next: ptr::null(),
                custom_border_color: bits.map(f32::from_bits),
                format: 0, // VK_FORMAT_UNDEFINED (enabled via customBorderColorWithoutFormat)
            }
        });
        let (p_next, vk_border_color) = match custom_info.as_ref() {
            Some(info) => (
                std::ptr::from_ref(info).cast::<c_void>(),
                VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
            ),
            None => (ptr::null(), eff_border_color),
        };
        let ci = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next,
            flags: 0,
            mag_filter,
            min_filter,
            mipmap_mode,
            address_mode_u: d3d12_address_to_vk(address_u),
            address_mode_v: d3d12_address_to_vk(address_v),
            address_mode_w: d3d12_address_to_vk(address_w),
            mip_lod_bias: eff_bias,
            anisotropy_enable: aniso_enable,
            max_anisotropy: eff_max_aniso,
            compare_enable,
            compare_op: d3d12_cmp_to_vk(comparison_func),
            min_lod: eff_min_lod,
            max_lod: eff_max_lod,
            border_color: vk_border_color,
            unnormalized_coordinates: 0,
        };
        let mut handle: VkSampler = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_sampler)(self.vk_dev.vk_device(), &ci, ptr::null(), &mut handle)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateSampler failed",
            ));
        }
        if custom_info.is_some() {
            self.custom_border_sampler_count = self.custom_border_sampler_count.saturating_add(1);
        }
        self.samplers.insert(key, handle);
        Ok(handle)
    }

    #[cfg(test)]
    pub(super) fn build_layout_for_bindings(
        &self,
        bindings: &[D3d12ExecShaderBindingSpec],
        default_stages: u32,
    ) -> Result<CompiledPsoSetLayout, AlError> {
        let empty_arr = BTreeMap::new();
        let empty_texel = BTreeMap::new();
        self.build_layout_for_bindings_with_arrays(
            bindings,
            default_stages,
            true,
            &empty_arr,
            &empty_texel,
        )
    }

    pub(super) fn build_layout_for_bindings_with_arrays(
        &self,
        bindings: &[D3d12ExecShaderBindingSpec],
        default_stages: u32,
        allow_push_descriptor: bool,
        array_counts: &BTreeMap<u32, DescriptorArrayLen>,
        texel_bindings: &BTreeMap<u32, bool>,
    ) -> Result<CompiledPsoSetLayout, AlError> {
        let mut seen: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
        let mut any_bindless = false;
        let mut any_array = false;
        let allow_bindless = self.vk_dev.adapter_info().capabilities.descriptor_indexing;
        for b in bindings {
            let spv_arr_len = array_counts.get(&b.spirv_binding).copied();
            let eff_kind = match texel_bindings.get(&b.spirv_binding).copied() {
                Some(false) if matches!(b.kind, 1 | 5 | 8) => 12,
                Some(true) if b.kind == 10 => 13,
                _ => b.kind,
            };
            let resolve_scalar_or_array = |base_count: u32| -> (u32, bool) {
                match spv_arr_len {
                    Some(DescriptorArrayLen::Runtime) => (
                        if allow_bindless {
                            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY
                        } else {
                            1
                        },
                        true,
                    ),
                    Some(DescriptorArrayLen::Fixed(n)) if n > 1 => {
                        (n.min(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY), true)
                    }
                    _ => (base_count, base_count > 1),
                }
            };
            let (vk_ty, count) = match eff_kind {
                0 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, c)
                }
                1 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c)
                }
                2 | 4 | 9 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c)
                }
                3 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_SAMPLER, c)
                }
                10 if is_bindless_storage_image_spec(b) => {
                    any_bindless = true;
                    let c = match spv_arr_len {
                        Some(DescriptorArrayLen::Fixed(n)) if n > 1 => {
                            n.min(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY)
                        }
                        _ if allow_bindless => BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
                        _ => 1,
                    };
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c)
                }
                10 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, c)
                }
                11 => (VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1),
                12 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, c)
                }
                13 => {
                    let (c, is_arr) = resolve_scalar_or_array(1);
                    any_bindless |= is_arr;
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, c)
                }
                5 | 8 => {
                    any_bindless = true;
                    let c = match spv_arr_len {
                        Some(DescriptorArrayLen::Fixed(n)) => {
                            n.clamp(1, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY)
                        }
                        _ if allow_bindless => BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
                        _ => 1,
                    };
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c)
                }
                6 => {
                    any_bindless = true;
                    let c = match spv_arr_len {
                        Some(DescriptorArrayLen::Fixed(n)) => {
                            n.clamp(1, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY)
                        }
                        _ if allow_bindless => BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
                        _ => 1,
                    };
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, c)
                }
                7 => {
                    any_bindless = true;
                    let c = match spv_arr_len {
                        Some(DescriptorArrayLen::Fixed(n)) => {
                            n.clamp(1, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY)
                        }
                        _ if allow_bindless => BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
                        _ => 1,
                    };
                    any_array |= c > 1;
                    (VK_DESCRIPTOR_TYPE_SAMPLER, c)
                }
                _ => (VK_DESCRIPTOR_TYPE_SAMPLER, 1),
            };
            let entry = seen
                .entry(b.spirv_binding)
                .or_insert((vk_ty, default_stages, count));
            if entry.0 != vk_ty {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!(
                        "conflicting descriptor types at spirv_binding {}: existing={:?}, incoming={:?}",
                        b.spirv_binding, entry.0, vk_ty
                    ),
                ));
            }
            entry.1 |= default_stages;
            entry.2 = entry.2.max(count);
        }
        let mut binding_remap = BTreeMap::new();
        if seen.keys().any(|&b| b >= 400) {
            for (dense, &logical) in seen.keys().enumerate() {
                binding_remap.insert(logical, dense as u32);
            }
        }
        let dsl_bindings: Vec<VkDescriptorSetLayoutBinding> = seen
            .iter()
            .map(
                |(&binding, &(ty, stages, count))| VkDescriptorSetLayoutBinding {
                    binding: binding_remap.get(&binding).copied().unwrap_or(binding),
                    descriptor_type: ty,
                    descriptor_count: count,
                    stage_flags: stages,
                    p_immutable_samplers: ptr::null(),
                },
            )
            .collect();
        let caps = &self.vk_dev.adapter_info().capabilities;
        let ubo_uab = self.vk_dev.supports_uniform_buffer_update_after_bind();
        let ssbo_uab = self.vk_dev.supports_storage_buffer_update_after_bind();
        let simg_uab = self.vk_dev.supports_storage_image_update_after_bind();
        let utb_uab = self
            .vk_dev
            .supports_uniform_texel_buffer_update_after_bind();
        let stb_uab = self
            .vk_dev
            .supports_storage_texel_buffer_update_after_bind();
        let bind_flags = bindless_binding_flags(
            dsl_bindings
                .iter()
                .map(|b| (b.descriptor_type, b.descriptor_count)),
            any_bindless,
            allow_bindless,
            caps.partially_bound,
            ubo_uab,
            caps.update_after_bind,
            ssbo_uab,
            simg_uab,
            utb_uab,
            stb_uab,
        );
        let has_binding_flags = !bind_flags.is_empty();
        let any_uab_flag = bind_flags
            .iter()
            .any(|&f| (f & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) != 0);
        let total_descriptors: u32 = dsl_bindings
            .iter()
            .map(|b| b.descriptor_count)
            .fold(0u32, u32::saturating_add);
        let uses_push_descriptor = allow_push_descriptor
            && !any_bindless
            && !any_array
            && !has_binding_flags
            && total_descriptors > 0
            && total_descriptors <= 32
            && caps.push_descriptor
            && self.fns.cmd_push_descriptor_set_khr.is_some();
        let flags_ci = VkDescriptorSetLayoutBindingFlagsCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            p_next: ptr::null(),
            binding_count: bind_flags.len() as u32,
            p_binding_flags: bind_flags.as_ptr(),
        };
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: if has_binding_flags {
                (&raw const flags_ci).cast()
            } else {
                ptr::null()
            },
            flags: if uses_push_descriptor {
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
            } else if any_uab_flag {
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
            } else {
                0
            },
            binding_count: dsl_bindings.len() as u32,
            p_bindings: if dsl_bindings.is_empty() {
                ptr::null()
            } else {
                dsl_bindings.as_ptr()
            },
        };
        let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
        let dsl_res = unsafe {
            (self.fns.create_descriptor_set_layout)(
                self.vk_dev.vk_device(),
                &dsl_ci,
                ptr::null(),
                &mut set_layout,
            )
        };
        if dsl_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!(
                    "vkCreateDescriptorSetLayout failed ({dsl_res}): flags=0x{:x} count={} uab={any_uab_flag} bindings={:?} bind_flags={:?}",
                    dsl_ci.flags,
                    dsl_bindings.len(),
                    dsl_bindings
                        .iter()
                        .map(|b| (b.binding, b.descriptor_type, b.descriptor_count, b.stage_flags))
                        .collect::<Vec<_>>(),
                    bind_flags,
                ),
            ));
        }
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_pipeline_layout)(
                self.vk_dev.vk_device(),
                &pl_ci,
                ptr::null(),
                &mut pipe_layout,
            )
        } != VK_SUCCESS
        {
            unsafe {
                (self.fns.destroy_descriptor_set_layout)(
                    self.vk_dev.vk_device(),
                    set_layout,
                    ptr::null(),
                );
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreatePipelineLayout failed",
            ));
        }
        let uses_update_after_bind = any_uab_flag;
        let mut descriptor_counts = [0u32; 8];
        for &(_, ty, _, count) in &seen
            .iter()
            .map(|(&b, &(ty, st, c))| (b, ty, st, c))
            .collect::<Vec<_>>()
        {
            match ty {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                    descriptor_counts[0] = descriptor_counts[0].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                    descriptor_counts[1] = descriptor_counts[1].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                    descriptor_counts[2] = descriptor_counts[2].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE => {
                    descriptor_counts[4] = descriptor_counts[4].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    descriptor_counts[5] = descriptor_counts[5].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER => {
                    descriptor_counts[6] = descriptor_counts[6].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    descriptor_counts[7] = descriptor_counts[7].saturating_add(count);
                }
                _ => {
                    descriptor_counts[3] = descriptor_counts[3].saturating_add(count);
                }
            }
        }
        let binding_counts: BTreeMap<u32, u32> = seen
            .iter()
            .filter_map(|(&b, &(_, _, count))| (count > 1).then_some((b, count)))
            .collect();
        let binding_defs: Arc<[(u32, u32, u32)]> = seen
            .into_iter()
            .map(|(b, (ty, _, _))| {
                let vk_b = binding_remap.get(&b).copied().unwrap_or(b);
                (b, ty, vk_b)
            })
            .collect::<Vec<_>>()
            .into();
        Ok(CompiledPsoSetLayout {
            set_layout,
            pipe_layout,
            binding_defs,
            descriptor_counts,
            uses_update_after_bind,
            uses_push_descriptor,
            binding_remap,
            storage_image_kinds: Arc::new(BTreeMap::new()),
            binding_counts: Arc::new(binding_counts),
        })
    }

    fn resolve_storage_image_view(
        &mut self,
        resource_id: u64,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
        view_dimension: u32,
        expected_kind: Option<StorageImageScalarKind>,
    ) -> Result<u64, AlError> {
        if let Some(img) = self.images.get(&resource_id) {
            if img.has_storage_usage {
                let is_array_view = matches!(view_dimension, 3 | 5);
                let is_3d_view = view_dimension == 8;
                let fmt_override = storage_image_vk_format_override(
                    img.dxgi_format,
                    img.is_mutable,
                    expected_kind,
                );
                return self.get_or_create_storage_image_view_for_id(
                    resource_id,
                    mip_slice,
                    first_array_slice,
                    array_size,
                    is_array_view,
                    is_3d_view,
                    fmt_override,
                );
            }
        }
        let dt = self.dummy_storage_tex.as_ref().unwrap();
        Ok(*dt.views.values().next().unwrap())
    }

    pub(super) fn take_buffer_views_for_vk_buffer(
        &mut self,
        vk_buf: crate::vulkan::VkBuffer,
    ) -> Vec<super::ffi::VkBufferView> {
        let matching: Vec<(u64, u32, u64, u64)> = self
            .buffer_views
            .keys()
            .copied()
            .filter(|&(buf, _, _, _)| buf == vk_buf)
            .collect();
        let mut out = Vec::with_capacity(matching.len());
        for key in matching {
            if let Some(bv) = self.buffer_views.remove(&key) {
                out.push(bv);
            }
        }
        out
    }

    pub(super) fn destroy_buffer_views_for_vk_buffer(&mut self, vk_buf: crate::vulkan::VkBuffer) {
        let dev = self.vk_dev.vk_device();
        let destroy_fn = self.fns.destroy_buffer_view;
        for bv in self.take_buffer_views_for_vk_buffer(vk_buf) {
            unsafe { destroy_fn(dev, bv, ptr::null()) };
        }
    }

    fn resolve_texel_buffer_view(
        &mut self,
        resource_id: u64,
        dxgi_format: u32,
        offset: u64,
        size: u64,
    ) -> Result<VkBufferView, AlError> {
        let (buf, buf_size) = if let Some(b) = self.buffers.get(&resource_id) {
            (b.buffer, b.size_bytes)
        } else {
            let db = self.dummy_buf.as_ref().unwrap();
            (db.buffer, db.size_bytes)
        };
        let vk_fmt = if dxgi_format == 0 {
            VK_FORMAT_R32_UINT
        } else {
            dxgi_to_vk_image_format(dxgi_format, false)
        };
        let texel_bytes = vk_format_texel_bytes(vk_fmt).max(1);
        let align = self
            .vk_dev
            .adapter_info()
            .min_texel_buffer_offset_alignment
            .max(16);
        let safe_off = (offset.min(buf_size.saturating_sub(texel_bytes)) / align) * align;
        let safe_rng = if size == 0 {
            VK_WHOLE_SIZE
        } else {
            let avail = buf_size.saturating_sub(safe_off);
            let clamped = (size.min(avail) / texel_bytes) * texel_bytes;
            if clamped < texel_bytes {
                VK_WHOLE_SIZE
            } else {
                clamped
            }
        };
        let key = (buf, vk_fmt, safe_off, safe_rng);
        if let Some(&bv) = self.buffer_views.get(&key) {
            return Ok(bv);
        }
        let ci = VkBufferViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            buffer: buf,
            format: vk_fmt,
            offset: safe_off,
            range: safe_rng,
        };
        let mut bv: VkBufferView = 0;
        let res = unsafe {
            (self.fns.create_buffer_view)(self.vk_dev.vk_device(), &ci, ptr::null(), &mut bv)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateBufferView failed: {res}"),
            ));
        }
        self.buffer_views.insert(key, bv);
        Ok(bv)
    }

    fn resolve_accel_handle_for_res(&self, resource_id: u64, byte_offset: u64) -> u64 {
        if resource_id != 0 {
            if let Some(a) = self.accel_structs.get(&(resource_id, byte_offset)) {
                return a.handle;
            }
            if let Some((_, a)) = self
                .accel_structs
                .iter()
                .find(|((rid, _), _)| *rid == resource_id)
            {
                return a.handle;
            }
        }
        self.accel_structs
            .values()
            .next()
            .map(|a| a.handle)
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_or_push_descriptors<'cmd>(
        &mut self,
        vk_cmd: VkCommandBuffer,
        bind_point: u32,
        pool_state: &mut BatchDescPoolState,
        pipe_layout: VkPipelineLayout,
        set_layout: VkDescriptorSetLayout,
        binding_defs: &[(u32, u32, u32)],
        storage_image_kinds: Option<&BTreeMap<u32, StorageImageScalarKind>>,
        binding_counts: Option<&BTreeMap<u32, u32>>,
        uses_push_descriptor: bool,
        provided: &'cmd [D3d12ExecBoundSlot],
        scratch: &mut DescriptorWriteScratch,
        dset_cache: &mut BatchDsetCache,
        last_desc_key: &mut Option<(VkPipelineLayout, &'cmd [D3d12ExecBoundSlot])>,
        last_bound_dset: &mut (VkPipelineLayout, VkDescriptorSet),
    ) -> Result<(), AlError> {
        if binding_defs.is_empty() {
            return Ok(());
        }
        if descriptors_match_cached(last_desc_key, pipe_layout, provided) {
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.bind_dset_identical_reused += 1;
            }
            return Ok(());
        }
        if uses_push_descriptor {
            if let Some(push_fn) = self.fns.cmd_push_descriptor_set_khr {
                self.resolve_descriptor_infos_into_scratch(
                    scratch,
                    binding_defs,
                    provided,
                    storage_image_kinds,
                    binding_counts,
                )?;
                build_writes_from_scratch(scratch, VK_NULL_HANDLE);
                if !scratch.writes.is_empty() {
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.push_descriptor_sets += 1;
                        prof.counters.descriptor_writes += scratch.writes.len() as u64;
                    }
                    unsafe {
                        push_fn(
                            vk_cmd,
                            bind_point,
                            pipe_layout,
                            0,
                            scratch.writes.len() as u32,
                            scratch.writes.as_ptr(),
                        );
                    }
                }
                *last_desc_key = Some((pipe_layout, provided));
                *last_bound_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                return Ok(());
            }
        }
        let dset = self.allocate_and_write_descriptor_set_cached(
            pool_state,
            set_layout,
            binding_defs,
            provided,
            storage_image_kinds,
            binding_counts,
            scratch,
            Some(dset_cache),
        )?;
        *last_desc_key = Some((pipe_layout, provided));
        if dset != VK_NULL_HANDLE && *last_bound_dset != (pipe_layout, dset) {
            *last_bound_dset = (pipe_layout, dset);
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.bind_dset += 1;
            }
            unsafe {
                (self.fns.cmd_bind_descriptor_sets)(
                    vk_cmd,
                    bind_point,
                    pipe_layout,
                    0,
                    1,
                    &dset,
                    0,
                    ptr::null(),
                );
            }
        }
        Ok(())
    }

    pub(super) fn alloc_single_descriptor_set(
        &self,
        pool_state: &mut BatchDescPoolState,
        set_layout: VkDescriptorSetLayout,
    ) -> Result<VkDescriptorSet, AlError> {
        if pool_state.active_pool == VK_NULL_HANDLE {
            let growth = BatchDescriptorPoolBudget {
                set_count: pool_state.budget.set_count.max(16),
                ubo_cnt: pool_state.budget.ubo_cnt.max(16),
                ssbo_cnt: pool_state.budget.ssbo_cnt.max(16),
                img_cnt: pool_state.budget.img_cnt.max(16),
                samp_cnt: pool_state.budget.samp_cnt.max(16),
                storage_img_cnt: pool_state.budget.storage_img_cnt.max(16),
                as_cnt: pool_state.budget.as_cnt.max(4),
                utb_cnt: pool_state.budget.utb_cnt.max(8),
                stb_cnt: pool_state.budget.stb_cnt.max(8),
                needs_update_after_bind: pool_state.budget.needs_update_after_bind,
            };
            pool_state.active_pool = self.create_descriptor_pool_for_budget(&growth)?;
            pool_state.budget = growth;
        }
        let mut dset: VkDescriptorSet = VK_NULL_HANDLE;
        let mut alloc_ci = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: pool_state.active_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut alloc_res = unsafe {
            (self.fns.allocate_descriptor_sets)(self.vk_dev.vk_device(), &alloc_ci, &mut dset)
        };
        if crate::pso_cache::is_pool_exhaustion_vk_result(alloc_res)
            && pool_state.overflow_pools.len() < MAX_OVERFLOW_DESC_POOLS_PER_BATCH
        {
            let next_sets = pool_state.budget.set_count.max(16).saturating_mul(2);
            let growth = BatchDescriptorPoolBudget {
                set_count: next_sets,
                ubo_cnt: pool_state.budget.ubo_cnt.max(16).saturating_mul(2),
                ssbo_cnt: pool_state.budget.ssbo_cnt.max(16).saturating_mul(2),
                img_cnt: pool_state.budget.img_cnt.max(16).saturating_mul(2),
                samp_cnt: pool_state.budget.samp_cnt.max(16).saturating_mul(2),
                storage_img_cnt: pool_state.budget.storage_img_cnt.max(16).saturating_mul(2),
                as_cnt: pool_state.budget.as_cnt.max(4).saturating_mul(2),
                utb_cnt: pool_state.budget.utb_cnt.max(8).saturating_mul(2),
                stb_cnt: pool_state.budget.stb_cnt.max(8).saturating_mul(2),
                needs_update_after_bind: pool_state.budget.needs_update_after_bind,
            };
            let new_pool = self.create_descriptor_pool_for_budget(&growth)?;
            let old_pool = std::mem::replace(&mut pool_state.active_pool, new_pool);
            if old_pool != VK_NULL_HANDLE {
                pool_state.overflow_pools.push(old_pool);
            }
            pool_state.budget = growth;
            alloc_ci.descriptor_pool = new_pool;
            alloc_res = unsafe {
                (self.fns.allocate_descriptor_sets)(self.vk_dev.vk_device(), &alloc_ci, &mut dset)
            };
        }
        if alloc_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateDescriptorSets failed: {alloc_res}"),
            ));
        }
        Ok(dset)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate_and_write_descriptor_set_cached(
        &mut self,
        pool_state: &mut BatchDescPoolState,
        set_layout: VkDescriptorSetLayout,
        binding_defs: &[(u32, u32, u32)],
        provided: &[D3d12ExecBoundSlot],
        storage_image_kinds: Option<&BTreeMap<u32, StorageImageScalarKind>>,
        binding_counts: Option<&BTreeMap<u32, u32>>,
        scratch: &mut DescriptorWriteScratch,
        dset_cache: Option<&mut BatchDsetCache>,
    ) -> Result<VkDescriptorSet, AlError> {
        if binding_defs.is_empty() {
            return Ok(VK_NULL_HANDLE);
        }
        self.resolve_descriptor_infos_into_scratch(
            scratch,
            binding_defs,
            provided,
            storage_image_kinds,
            binding_counts,
        )?;
        if let Some(cache) = &dset_cache {
            if let Some(cached) = cache.lookup(set_layout, &scratch.infos) {
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.bind_dset_cached_reused += 1;
                }
                return Ok(cached);
            }
        }
        let dset = self.alloc_single_descriptor_set(pool_state, set_layout)?;
        build_writes_from_scratch(scratch, dset);
        if !scratch.writes.is_empty() {
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.descriptor_writes += scratch.writes.len() as u64;
            }
            unsafe {
                (self.fns.update_descriptor_sets)(
                    self.vk_dev.vk_device(),
                    scratch.writes.len() as u32,
                    scratch.writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }
        if let Some(cache) = dset_cache {
            cache.insert(set_layout, &scratch.infos, dset);
        }
        Ok(dset)
    }

    fn resolve_descriptor_infos_into_scratch(
        &mut self,
        scratch: &mut DescriptorWriteScratch,
        binding_defs: &[(u32, u32, u32)],
        provided: &[D3d12ExecBoundSlot],
        storage_image_kinds: Option<&BTreeMap<u32, StorageImageScalarKind>>,
        binding_counts: Option<&BTreeMap<u32, u32>>,
    ) -> Result<(), AlError> {
        type InfoKind = ResolvedDescInfo;
        let infos = &mut scratch.infos;
        infos.clear();

        for &(logical_binding, vk_ty, binding) in binding_defs {
            let matched = provided.iter().find(|p| p.spirv_binding == logical_binding);
            if let Some(D3d12ExecResolvedBinding::DescriptorArray(items)) =
                matched.map(|m| &m.payload)
            {
                let entries: &[(u32, D3d12ExecResolvedBinding)] = items.as_slice();
                if entries.is_empty() {
                    match vk_ty {
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Buf(VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: db.size_bytes,
                                }),
                            ));
                        }
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Buf(VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: VK_WHOLE_SIZE,
                                }),
                            ));
                        }
                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                            let dt = self.dummy_tex.as_ref().unwrap();
                            let view = *dt.views.values().next().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Img(VkDescriptorImageInfo {
                                    sampler: 0,
                                    image_view: view,
                                    image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                }),
                            ));
                        }
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE => {
                            let dt = self.dummy_storage_tex.as_ref().unwrap();
                            let view = *dt.views.values().next().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Img(VkDescriptorImageInfo {
                                    sampler: 0,
                                    image_view: view,
                                    image_layout: VK_IMAGE_LAYOUT_GENERAL,
                                }),
                            ));
                        }
                        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                        | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                            let fixed_count =
                                binding_counts.and_then(|m| m.get(&logical_binding).copied());
                            let fill_count = match fixed_count {
                                Some(c)
                                    if c <= 64
                                        || !self
                                            .vk_dev
                                            .adapter_info()
                                            .capabilities
                                            .partially_bound =>
                                {
                                    c.max(1)
                                }
                                _ => 1,
                            };
                            let fallback_bv = self.resolve_texel_buffer_view(0, 0, 0, 0)?;
                            for slot in 0..fill_count {
                                infos.push((binding, slot, vk_ty, InfoKind::TexelBuf(fallback_bv)));
                            }
                        }
                        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                            let h = self.resolve_accel_handle_for_res(0, 0);
                            if h != 0 {
                                infos.push((binding, 0, vk_ty, InfoKind::Accel(h)));
                            }
                        }
                        _ => {
                            infos.push((
                                binding,
                                0,
                                VK_DESCRIPTOR_TYPE_SAMPLER,
                                InfoKind::Img(VkDescriptorImageInfo {
                                    sampler: self.default_sampler,
                                    image_view: 0,
                                    image_layout: 0,
                                }),
                            ));
                        }
                    }
                } else {
                    let caps = &self.vk_dev.adapter_info().capabilities;
                    let fixed_count = binding_counts.and_then(|m| m.get(&logical_binding).copied());
                    let max_arr_idx = match fixed_count {
                        Some(c) => c.saturating_sub(1),
                        None if caps.descriptor_indexing
                            && caps.partially_bound
                            && caps.runtime_descriptor_array =>
                        {
                            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY - 1
                        }
                        None => 0,
                    };
                    let is_texel_array = matches!(
                        vk_ty,
                        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                            | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                    );
                    let texel_fallback_fmt =
                        if is_texel_array {
                            entries
                                .iter()
                                .find_map(|(_, sub)| match sub {
                                    D3d12ExecResolvedBinding::TexelBuffer {
                                        dxgi_format, ..
                                    } if *dxgi_format != 0 => Some(*dxgi_format),
                                    _ => None,
                                })
                                .unwrap_or(0)
                        } else {
                            0
                        };
                    let fill_count = if is_texel_array {
                        match fixed_count {
                            Some(c) if c <= 64 || !caps.partially_bound => c,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    let mut texel_written_mask: u64 = 0;
                    let mut texel_written_vec: Option<Vec<bool>> =
                        (fill_count > 64).then(|| vec![false; fill_count as usize]);
                    for (arr_idx, sub) in entries {
                        let dst_idx = (*arr_idx).min(max_arr_idx);
                        match (vk_ty, sub) {
                            (
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                D3d12ExecResolvedBinding::UniformBuffer {
                                    resource_id,
                                    offset,
                                    size,
                                },
                            ) => {
                                let info = if let Some(b) = self.buffers.get(resource_id) {
                                    let off = (*offset).min(b.size_bytes.saturating_sub(16));
                                    let rng = if *size == 0 {
                                        b.size_bytes - off
                                    } else {
                                        (*size).min(b.size_bytes - off).max(16)
                                    };
                                    VkDescriptorBufferInfo {
                                        buffer: b.buffer,
                                        offset: off,
                                        range: rng,
                                    }
                                } else {
                                    let db = self.dummy_buf.as_ref().unwrap();
                                    VkDescriptorBufferInfo {
                                        buffer: db.buffer,
                                        offset: 0,
                                        range: db.size_bytes,
                                    }
                                };
                                infos.push((binding, dst_idx, vk_ty, InfoKind::Buf(info)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                D3d12ExecResolvedBinding::InlineConstants { words },
                            ) => {
                                let (buf, offset, range) = self.alloc_inline_ubo_slice(words)?;
                                infos.push((
                                    binding,
                                    dst_idx,
                                    vk_ty,
                                    InfoKind::Buf(VkDescriptorBufferInfo {
                                        buffer: buf,
                                        offset,
                                        range,
                                    }),
                                ));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id,
                                    offset,
                                    size,
                                },
                            ) => {
                                let info = if let Some(b) = self.buffers.get(resource_id) {
                                    let off = (*offset).min(b.size_bytes.saturating_sub(4));
                                    let rng = if *size == 0 {
                                        VK_WHOLE_SIZE
                                    } else {
                                        (*size).min(b.size_bytes - off).max(4)
                                    };
                                    VkDescriptorBufferInfo {
                                        buffer: b.buffer,
                                        offset: off,
                                        range: rng,
                                    }
                                } else {
                                    let db = self.dummy_buf.as_ref().unwrap();
                                    VkDescriptorBufferInfo {
                                        buffer: db.buffer,
                                        offset: 0,
                                        range: VK_WHOLE_SIZE,
                                    }
                                };
                                infos.push((binding, dst_idx, vk_ty, InfoKind::Buf(info)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                D3d12ExecResolvedBinding::TextureSrv {
                                    resource_id,
                                    most_detailed_mip,
                                    mip_levels,
                                    dxgi_format,
                                    view_dimension,
                                    shader_4_component_mapping,
                                    first_array_slice,
                                    array_size,
                                },
                            ) => {
                                let (view, layout) = if self.images.contains_key(resource_id) {
                                    let v = self.get_or_create_srv_view_for_id(
                                        *resource_id,
                                        *dxgi_format,
                                        *view_dimension,
                                        *shader_4_component_mapping,
                                        *most_detailed_mip,
                                        *mip_levels,
                                        *first_array_slice,
                                        *array_size,
                                    )?;
                                    let l = self.images.get(resource_id).map_or(
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        |img| {
                                            super::barriers::srv_image_layout_for_subrange(
                                                img,
                                                *most_detailed_mip,
                                                *mip_levels,
                                                *first_array_slice,
                                                *array_size,
                                            )
                                        },
                                    );
                                    (v, l)
                                } else {
                                    let dt = self.dummy_tex.as_ref().unwrap();
                                    (
                                        *dt.views.values().next().unwrap(),
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    )
                                };
                                infos.push((
                                    binding,
                                    dst_idx,
                                    vk_ty,
                                    InfoKind::Img(VkDescriptorImageInfo {
                                        sampler: 0,
                                        image_view: view,
                                        image_layout: layout,
                                    }),
                                ));
                            }
                            (VK_DESCRIPTOR_TYPE_SAMPLER, samp_binding) => {
                                let samp = self.get_or_create_sampler(samp_binding)?;
                                infos.push((
                                    binding,
                                    dst_idx,
                                    VK_DESCRIPTOR_TYPE_SAMPLER,
                                    InfoKind::Img(VkDescriptorImageInfo {
                                        sampler: samp,
                                        image_view: 0,
                                        image_layout: 0,
                                    }),
                                ));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                D3d12ExecResolvedBinding::StorageImage {
                                    resource_id,
                                    mip_slice,
                                    first_array_slice,
                                    array_size,
                                    view_dimension,
                                },
                            ) => {
                                let expected_kind = storage_image_kinds
                                    .and_then(|m| m.get(&logical_binding).copied());
                                let view = self.resolve_storage_image_view(
                                    *resource_id,
                                    *mip_slice,
                                    *first_array_slice,
                                    *array_size,
                                    *view_dimension,
                                    expected_kind,
                                )?;
                                infos.push((
                                    binding,
                                    dst_idx,
                                    vk_ty,
                                    InfoKind::Img(VkDescriptorImageInfo {
                                        sampler: 0,
                                        image_view: view,
                                        image_layout: VK_IMAGE_LAYOUT_GENERAL,
                                    }),
                                ));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                                D3d12ExecResolvedBinding::TexelBuffer {
                                    resource_id,
                                    dxgi_format,
                                    offset,
                                    size,
                                },
                            ) => {
                                let eff_fmt = if *dxgi_format == 0 {
                                    texel_fallback_fmt
                                } else {
                                    *dxgi_format
                                };
                                let bv = self.resolve_texel_buffer_view(
                                    *resource_id,
                                    eff_fmt,
                                    *offset,
                                    *size,
                                )?;
                                if fill_count > 0 && dst_idx < fill_count {
                                    if let Some(v) = texel_written_vec.as_mut() {
                                        v[dst_idx as usize] = true;
                                    } else {
                                        texel_written_mask |= 1u64 << dst_idx;
                                    }
                                }
                                infos.push((binding, dst_idx, vk_ty, InfoKind::TexelBuf(bv)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                                D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id,
                                    offset,
                                    size,
                                },
                            ) => {
                                let bv = self.resolve_texel_buffer_view(
                                    *resource_id,
                                    texel_fallback_fmt,
                                    *offset,
                                    *size,
                                )?;
                                if fill_count > 0 && dst_idx < fill_count {
                                    if let Some(v) = texel_written_vec.as_mut() {
                                        v[dst_idx as usize] = true;
                                    } else {
                                        texel_written_mask |= 1u64 << dst_idx;
                                    }
                                }
                                infos.push((binding, dst_idx, vk_ty, InfoKind::TexelBuf(bv)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                                _,
                            ) => {
                                let bv =
                                    self.resolve_texel_buffer_view(0, texel_fallback_fmt, 0, 0)?;
                                if fill_count > 0 && dst_idx < fill_count {
                                    if let Some(v) = texel_written_vec.as_mut() {
                                        v[dst_idx as usize] = true;
                                    } else {
                                        texel_written_mask |= 1u64 << dst_idx;
                                    }
                                }
                                infos.push((binding, dst_idx, vk_ty, InfoKind::TexelBuf(bv)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                D3d12ExecResolvedBinding::AccelerationStructure {
                                    resource_id,
                                    offset,
                                },
                            )
                            | (
                                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id,
                                    offset,
                                    ..
                                },
                            ) => {
                                let h = self.resolve_accel_handle_for_res(*resource_id, *offset);
                                if h != 0 {
                                    infos.push((binding, dst_idx, vk_ty, InfoKind::Accel(h)));
                                }
                            }
                            _ => {}
                        }
                    }
                    if fill_count > 0 {
                        let mut fallback_bv: Option<VkBufferView> = None;
                        for slot in 0..fill_count {
                            let is_written = if let Some(v) = texel_written_vec.as_ref() {
                                v[slot as usize]
                            } else {
                                (texel_written_mask & (1u64 << slot)) != 0
                            };
                            if !is_written {
                                let bv = match fallback_bv {
                                    Some(v) => v,
                                    None => {
                                        let v = self.resolve_texel_buffer_view(
                                            0,
                                            texel_fallback_fmt,
                                            0,
                                            0,
                                        )?;
                                        fallback_bv = Some(v);
                                        v
                                    }
                                };
                                infos.push((binding, slot, vk_ty, InfoKind::TexelBuf(bv)));
                            }
                        }
                    }
                }
                continue;
            }
            match vk_ty {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                    let info = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id,
                            offset,
                            size,
                        }) => {
                            if let Some(b) = self.buffers.get(resource_id) {
                                let off = (*offset).min(b.size_bytes.saturating_sub(16));
                                let rng = if *size == 0 {
                                    b.size_bytes - off
                                } else {
                                    (*size).min(b.size_bytes - off).max(16)
                                };
                                VkDescriptorBufferInfo {
                                    buffer: b.buffer,
                                    offset: off,
                                    range: rng,
                                }
                            } else {
                                let db = self.dummy_buf.as_ref().unwrap();
                                VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: db.size_bytes,
                                }
                            }
                        }
                        Some(D3d12ExecResolvedBinding::InlineConstants { words }) => {
                            let (buf, offset, range) = self.alloc_inline_ubo_slice(words)?;
                            VkDescriptorBufferInfo {
                                buffer: buf,
                                offset,
                                range,
                            }
                        }
                        _ => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            VkDescriptorBufferInfo {
                                buffer: db.buffer,
                                offset: 0,
                                range: db.size_bytes,
                            }
                        }
                    };
                    infos.push((binding, 0, vk_ty, InfoKind::Buf(info)));
                }
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                    let info = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id,
                            offset,
                            size,
                        }) => {
                            if let Some(b) = self.buffers.get(resource_id) {
                                let off = (*offset).min(b.size_bytes.saturating_sub(4));
                                let rng = if *size == 0 {
                                    VK_WHOLE_SIZE
                                } else {
                                    (*size).min(b.size_bytes - off).max(4)
                                };
                                VkDescriptorBufferInfo {
                                    buffer: b.buffer,
                                    offset: off,
                                    range: rng,
                                }
                            } else {
                                let db = self.dummy_buf.as_ref().unwrap();
                                VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: VK_WHOLE_SIZE,
                                }
                            }
                        }
                        _ => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            VkDescriptorBufferInfo {
                                buffer: db.buffer,
                                offset: 0,
                                range: VK_WHOLE_SIZE,
                            }
                        }
                    };
                    infos.push((binding, 0, vk_ty, InfoKind::Buf(info)));
                }
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                    let (view, layout) = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::TextureSrv {
                            resource_id,
                            most_detailed_mip,
                            mip_levels,
                            dxgi_format,
                            view_dimension,
                            shader_4_component_mapping,
                            first_array_slice,
                            array_size,
                        }) if self.images.contains_key(resource_id) => {
                            let v = self.get_or_create_srv_view_for_id(
                                *resource_id,
                                *dxgi_format,
                                *view_dimension,
                                *shader_4_component_mapping,
                                *most_detailed_mip,
                                *mip_levels,
                                *first_array_slice,
                                *array_size,
                            )?;
                            let l = self.images.get(resource_id).map_or(
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                |img| {
                                    super::barriers::srv_image_layout_for_subrange(
                                        img,
                                        *most_detailed_mip,
                                        *mip_levels,
                                        *first_array_slice,
                                        *array_size,
                                    )
                                },
                            );
                            (v, l)
                        }
                        _ => {
                            let dt = self.dummy_tex.as_ref().unwrap();
                            (
                                *dt.views.values().next().unwrap(),
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            )
                        }
                    };
                    infos.push((
                        binding,
                        0,
                        vk_ty,
                        InfoKind::Img(VkDescriptorImageInfo {
                            sampler: 0,
                            image_view: view,
                            image_layout: layout,
                        }),
                    ));
                }
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE => {
                    let view = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::StorageImage {
                            resource_id,
                            mip_slice,
                            first_array_slice,
                            array_size,
                            view_dimension,
                        }) => {
                            let expected_kind =
                                storage_image_kinds.and_then(|m| m.get(&logical_binding).copied());
                            self.resolve_storage_image_view(
                                *resource_id,
                                *mip_slice,
                                *first_array_slice,
                                *array_size,
                                *view_dimension,
                                expected_kind,
                            )?
                        }
                        _ => {
                            let dt = self.dummy_storage_tex.as_ref().unwrap();
                            *dt.views.values().next().unwrap()
                        }
                    };
                    infos.push((
                        binding,
                        0,
                        vk_ty,
                        InfoKind::Img(VkDescriptorImageInfo {
                            sampler: 0,
                            image_view: view,
                            image_layout: VK_IMAGE_LAYOUT_GENERAL,
                        }),
                    ));
                }
                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    let bv = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::TexelBuffer {
                            resource_id,
                            dxgi_format,
                            offset,
                            size,
                        }) => self.resolve_texel_buffer_view(
                            *resource_id,
                            *dxgi_format,
                            *offset,
                            *size,
                        )?,
                        Some(D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id,
                            offset,
                            size,
                        }) => self.resolve_texel_buffer_view(*resource_id, 0, *offset, *size)?,
                        _ => self.resolve_texel_buffer_view(0, 0, 0, 0)?,
                    };
                    infos.push((binding, 0, vk_ty, InfoKind::TexelBuf(bv)));
                }
                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let h = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::AccelerationStructure {
                            resource_id,
                            offset,
                        })
                        | Some(D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id,
                            offset,
                            ..
                        }) => self.resolve_accel_handle_for_res(*resource_id, *offset),
                        _ => self.resolve_accel_handle_for_res(0, 0),
                    };
                    if h != 0 {
                        infos.push((binding, 0, vk_ty, InfoKind::Accel(h)));
                    }
                }
                _ => {
                    let samp = match matched {
                        Some(slot) => self.get_or_create_sampler(&slot.payload)?,
                        None => self.default_sampler,
                    };
                    infos.push((
                        binding,
                        0,
                        VK_DESCRIPTOR_TYPE_SAMPLER,
                        InfoKind::Img(VkDescriptorImageInfo {
                            sampler: samp,
                            image_view: 0,
                            image_layout: 0,
                        }),
                    ));
                }
            }
        }

        Ok(())
    }
}

fn build_writes_from_scratch(scratch: &mut DescriptorWriteScratch, dset: VkDescriptorSet) {
    scratch.buf_infos.clear();
    scratch.img_infos.clear();
    scratch.texel_bufs.clear();
    scratch.accel_handles.clear();
    scratch.accel_writes.clear();
    scratch.writes.clear();

    for (_, _, _, info) in &scratch.infos {
        match *info {
            ResolvedDescInfo::Buffer {
                buffer,
                offset,
                range,
            } => {
                scratch.buf_infos.push(VkDescriptorBufferInfo {
                    buffer,
                    offset,
                    range,
                });
            }
            ResolvedDescInfo::Image {
                sampler,
                image_view,
                image_layout,
            } => {
                scratch.img_infos.push(VkDescriptorImageInfo {
                    sampler,
                    image_view,
                    image_layout,
                });
            }
            ResolvedDescInfo::TexelBuf(bv) => {
                scratch.texel_bufs.push(bv);
            }
            ResolvedDescInfo::Accel(h) => {
                scratch.accel_handles.push(h);
            }
        }
    }

    for i in 0..scratch.accel_handles.len() {
        scratch
            .accel_writes
            .push(VkWriteDescriptorSetAccelerationStructureKHR {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                p_next: ptr::null(),
                acceleration_structure_count: 1,
                p_acceleration_structures: (&raw const scratch.accel_handles[i]),
            });
    }

    let mut b_cur = 0usize;
    let mut i_cur = 0usize;
    let mut t_cur = 0usize;
    let mut a_cur = 0usize;
    scratch.writes.reserve(scratch.infos.len());
    for &(binding, arr_idx, vk_ty, info) in &scratch.infos {
        match info {
            ResolvedDescInfo::Buffer { .. } => {
                let p_buf = &raw const scratch.buf_infos[b_cur];
                b_cur += 1;
                scratch.writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: binding,
                    dst_array_element: arr_idx,
                    descriptor_count: 1,
                    descriptor_type: vk_ty,
                    p_image_info: ptr::null(),
                    p_buffer_info: p_buf,
                    p_texel_buffer_view: ptr::null(),
                });
            }
            ResolvedDescInfo::Image { .. } => {
                let p_img = &raw const scratch.img_infos[i_cur];
                i_cur += 1;
                scratch.writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: binding,
                    dst_array_element: arr_idx,
                    descriptor_count: 1,
                    descriptor_type: vk_ty,
                    p_image_info: p_img,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                });
            }
            ResolvedDescInfo::TexelBuf(_) => {
                let p_tb = &raw const scratch.texel_bufs[t_cur];
                t_cur += 1;
                scratch.writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: binding,
                    dst_array_element: arr_idx,
                    descriptor_count: 1,
                    descriptor_type: vk_ty,
                    p_image_info: ptr::null(),
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: p_tb,
                });
            }
            ResolvedDescInfo::Accel(_) => {
                let p_as = (&raw const scratch.accel_writes[a_cur]).cast();
                a_cur += 1;
                scratch.writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: p_as,
                    dst_set: dset,
                    dst_binding: binding,
                    dst_array_element: arr_idx,
                    descriptor_count: 1,
                    descriptor_type: vk_ty,
                    p_image_info: ptr::null(),
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bindless_binding_flags, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
    };

    #[test]
    fn bindless_binding_flags_fixed_arrays() {
        // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorBindingFlagBits.html
        let n = BINDLESS_DESCRIPTOR_ARRAY_CAPACITY;
        let flags = |counts: &[u32], update| {
            bindless_binding_flags(
                counts
                    .iter()
                    .copied()
                    .map(|c| (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, c)),
                true,
                true,
                true,
                update,
                update,
                update,
                update,
                update,
                update,
            )
        };
        assert_eq!(flags(&[1], false), [0x00]);
        assert_eq!(flags(&[n], false), [0x04]);
        assert_eq!(flags(&[n], true), [0x05]);
        assert_eq!(flags(&[n, 1, n], true), [0x05, 0x00, 0x05]);
        assert_eq!(flags(&[1, n], false), [0x00, 0x04]);

        // UniformBuffer / StorageBuffer / StorageImage / TexelBuffer must not set UPDATE_AFTER_BIND_BIT when their feature bit is false.
        let mixed = [
            (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, n),
            (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, n),
            (VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n),
            (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n),
            (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, n),
            (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, n),
        ];
        assert_eq!(
            bindless_binding_flags(
                mixed.into_iter(),
                true,
                true,
                true,
                false,
                true,
                false,
                false,
                false,
                false,
            ),
            [0x04, 0x05, 0x04, 0x04, 0x04, 0x04]
        );
        assert_eq!(
            bindless_binding_flags(
                mixed.into_iter(),
                true,
                true,
                true,
                true,
                true,
                false,
                true,
                true,
                false,
            ),
            [0x05, 0x05, 0x04, 0x05, 0x05, 0x04]
        );
        assert_eq!(
            bindless_binding_flags(
                mixed.into_iter(),
                true,
                true,
                true,
                false,
                true,
                false,
                false,
                false,
                true,
            ),
            [0x04, 0x05, 0x04, 0x04, 0x04, 0x05]
        );
    }

    #[test]
    fn bindless_binding_flags_omit_chain_without_required_features() {
        let counts = [(
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY,
        )];
        assert!(bindless_binding_flags(
            counts.into_iter(),
            true,
            false,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
        )
        .is_empty());
        assert!(bindless_binding_flags(
            counts.into_iter(),
            true,
            true,
            false,
            true,
            true,
            true,
            true,
            true,
            true,
        )
        .is_empty());
        assert!(bindless_binding_flags(
            [(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1)].into_iter(),
            false,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
        )
        .is_empty());
    }

    #[test]
    fn bound_slots_eq_matches_exact_slots_and_detects_differences() {
        use super::super::types::{D3d12ExecBoundSlot, D3d12ExecResolvedBinding};
        use super::bound_slots_eq;

        let make_slots = |ubo_off: u64, tex_id: u64| {
            vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 0,
                    stages: 0x11,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 1,
                        offset: ubo_off,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 16,
                    kind: 5,
                    stages: 0x10,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                        0,
                        D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
                    )]),
                },
            ]
        };

        let a = make_slots(0, 7);
        let b = make_slots(0, 7);
        let diff_off = make_slots(256, 7);
        let diff_tex = make_slots(0, 8);
        assert!(bound_slots_eq(&a, &b));
        assert!(!bound_slots_eq(&a, &diff_off));
        assert!(!bound_slots_eq(&a, &diff_tex));
        assert!(!bound_slots_eq(&a, &a[..1]));
    }

    #[test]
    fn storage_image_kinds_and_typeless_override_match_spirv_scalar_types() {
        use super::{
            extract_storage_image_kinds_into, storage_image_vk_format_override,
            StorageImageScalarKind,
        };
        use std::collections::BTreeMap;

        fn word(op: u16, wc: u16) -> u32 {
            ((wc as u32) << 16) | (op as u32)
        }

        // Minimal valid SPIR-V header + Set 0 Uint (b=3), Sint (b=4), Float (b=5) storage images
        // plus a Set 1 Uint image (ignored) and a Sampled=1 texture (ignored).
        let spirv = vec![
            0x0723_0203,
            0x0001_0300,
            0,
            32,
            0,
            // Decorate bindings & descriptor sets
            word(71, 4),
            10,
            33,
            3, // v10 binding 3
            word(71, 4),
            10,
            34,
            0, // v10 set 0
            word(71, 4),
            11,
            33,
            4, // v11 binding 4
            word(71, 4),
            12,
            33,
            5, // v12 binding 5
            word(71, 4),
            13,
            33,
            6, // v13 binding 6 (set 1)
            word(71, 4),
            13,
            34,
            1, // v13 set 1
            word(71, 4),
            14,
            33,
            7, // v14 binding 7 (sampled=1)
            // Types: %1=uint, %2=sint, %3=float
            word(21, 4),
            1,
            32,
            0,
            word(21, 4),
            2,
            32,
            1,
            word(22, 3),
            3,
            32,
            // OpTypeImage: %4=u32/Sampled=2, %5=i32/Sampled=2, %6=f32/Sampled=2, %7=u32/Sampled=1
            word(25, 9),
            4,
            1,
            2,
            0,
            0,
            0,
            2,
            0,
            word(25, 9),
            5,
            2,
            2,
            0,
            0,
            0,
            2,
            0,
            word(25, 9),
            6,
            3,
            2,
            0,
            0,
            0,
            2,
            0,
            word(25, 9),
            7,
            1,
            2,
            0,
            0,
            0,
            1,
            0,
            // Pointers
            word(32, 4),
            20,
            0,
            4,
            word(32, 4),
            21,
            0,
            5,
            word(32, 4),
            22,
            0,
            6,
            word(32, 4),
            23,
            0,
            7,
            // Variables
            word(59, 4),
            20,
            10,
            0,
            word(59, 4),
            21,
            11,
            0,
            word(59, 4),
            22,
            12,
            0,
            word(59, 4),
            20,
            13,
            0,
            word(59, 4),
            23,
            14,
            0,
        ];

        let mut kinds = BTreeMap::new();
        extract_storage_image_kinds_into(&spirv, &mut kinds);
        assert_eq!(kinds.get(&3), Some(&StorageImageScalarKind::Uint));
        assert_eq!(kinds.get(&4), Some(&StorageImageScalarKind::Sint));
        assert_eq!(kinds.get(&5), Some(&StorageImageScalarKind::Float));
        assert_eq!(kinds.get(&6), None);
        assert_eq!(kinds.get(&7), None);

        // DXGI_FORMAT_R32_TYPELESS (39)
        assert_eq!(
            storage_image_vk_format_override(39, true, Some(StorageImageScalarKind::Uint)),
            Some(98) // VK_FORMAT_R32_UINT
        );
        assert_eq!(
            storage_image_vk_format_override(39, true, Some(StorageImageScalarKind::Sint)),
            Some(99) // VK_FORMAT_R32_SINT
        );
        assert_eq!(
            storage_image_vk_format_override(39, true, Some(StorageImageScalarKind::Float)),
            Some(100) // VK_FORMAT_R32_SFLOAT
        );
        assert_eq!(
            storage_image_vk_format_override(39, false, Some(StorageImageScalarKind::Uint)),
            None
        );
        // DXGI_FORMAT_R32G32_TYPELESS (15) / R32G32_UINT (17) / R32G32_SINT (18) -> R64_UINT (110) / R64_SINT (111)
        for fmt in [15, 17, 18] {
            assert_eq!(
                storage_image_vk_format_override(fmt, true, Some(StorageImageScalarKind::Uint64)),
                Some(110)
            );
            assert_eq!(
                storage_image_vk_format_override(fmt, true, Some(StorageImageScalarKind::Sint64)),
                Some(111)
            );
        }
        assert_eq!(
            storage_image_vk_format_override(17, false, Some(StorageImageScalarKind::Uint64)),
            None
        );
    }

    #[test]
    fn sanitize_sampler_lod_and_aniso_clamps_limits_and_non_finite_values() {
        use super::sanitize_sampler_lod_and_aniso;
        // Non-finite inputs and negative min_lod (as used by D3D11 defaults).
        assert_eq!(
            sanitize_sampler_lod_and_aniso(
                0x55,
                f32::NAN,
                32,
                -f32::MAX,
                f32::NAN,
                true,
                8.0,
                15.0,
            ),
            (0.0, 1, 8.0, 0.0, 1000.0)
        );
        // Device without samplerAnisotropy disables anisotropy cleanly.
        assert_eq!(
            sanitize_sampler_lod_and_aniso(0x55, 25.0, 16, 2.0, 1.0, false, 16.0, 16.0),
            (16.0, 0, 1.0, 2.0, 2.0)
        );
        // Negative zero normalizes to +0.0 so SamplerKey dedups cleanly.
        let (bias, en, aniso, mn, mx) =
            sanitize_sampler_lod_and_aniso(0x15, -0.0, 1, -0.0, 3.0, true, 16.0, 16.0);
        assert_eq!(bias.to_bits(), 0.0f32.to_bits());
        assert_eq!(en, 0);
        assert_eq!(aniso, 1.0);
        assert_eq!(mn.to_bits(), 0.0f32.to_bits());
        assert_eq!(mx, 3.0);
    }

    #[test]
    fn extract_descriptor_array_counts_distinguishes_arrays_from_ssbo_blocks() {
        use super::{extract_descriptor_array_counts_into, DescriptorArrayLen};
        use std::collections::BTreeMap;

        fn push(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
            out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            out.extend_from_slice(ops);
        }

        let mut spv = vec![0x0723_0203, 0x0001_0500, 0, 64, 0];
        // Binding 16: StructuredBuffer array[3] (OpTypePointer(StorageBuffer, OpTypeArray(block, 3)))
        // Binding 17: Scalar StructuredBuffer (OpTypePointer(StorageBuffer, block)) -> must NOT appear
        // Binding 64: StorageImage array[2]
        // Binding 82: Runtime sampler array
        push(&mut spv, 71, &[40, 34, 0]);
        push(&mut spv, 71, &[40, 33, 16]);
        push(&mut spv, 71, &[41, 34, 0]);
        push(&mut spv, 71, &[41, 33, 17]);
        push(&mut spv, 71, &[42, 34, 0]);
        push(&mut spv, 71, &[42, 33, 64]);
        push(&mut spv, 71, &[43, 34, 0]);
        push(&mut spv, 71, &[43, 33, 82]);
        // Types
        push(&mut spv, 21, &[1, 32, 0]); // u32
        push(&mut spv, 43, &[1, 2, 3]); // const 3
        push(&mut spv, 43, &[1, 3, 2]); // const 2
        push(&mut spv, 29, &[4, 1]); // u32[]
        push(&mut spv, 30, &[5, 4]); // block struct { u32[] }
        push(&mut spv, 28, &[6, 5, 2]); // block[3]
        push(&mut spv, 32, &[7, 12, 6]); // ptr StorageBuffer block[3]
        push(&mut spv, 32, &[8, 12, 5]); // ptr StorageBuffer block
        push(&mut spv, 22, &[9, 32]); // f32
        push(&mut spv, 25, &[10, 9, 1, 0, 0, 0, 2, 0]); // storage image 2D
        push(&mut spv, 28, &[11, 10, 3]); // image[2]
        push(&mut spv, 32, &[12, 0, 11]); // ptr UniformConstant image[2]
        push(&mut spv, 26, &[13]); // sampler
        push(&mut spv, 29, &[14, 13]); // sampler[]
        push(&mut spv, 32, &[15, 0, 14]); // ptr UniformConstant sampler[]
                                          // Variables
        push(&mut spv, 59, &[7, 40, 12]);
        push(&mut spv, 59, &[8, 41, 12]);
        push(&mut spv, 59, &[12, 42, 0]);
        push(&mut spv, 59, &[15, 43, 0]);

        let mut counts = BTreeMap::new();
        extract_descriptor_array_counts_into(&spv, &mut counts);
        assert_eq!(counts.get(&16), Some(&DescriptorArrayLen::Fixed(3)));
        assert_eq!(counts.get(&17), None);
        assert_eq!(counts.get(&64), Some(&DescriptorArrayLen::Fixed(2)));
        assert_eq!(counts.get(&82), Some(&DescriptorArrayLen::Runtime));
    }

    #[test]
    fn extract_texel_buffer_bindings_distinguishes_sampled_and_storage_buffers() {
        use super::extract_texel_buffer_bindings_into;
        let mut spv = vec![0x0723_0203, 0x0001_0400, 0, 32, 0];
        let mut push = |op: u16, ops: &[u32]| {
            spv.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            spv.extend_from_slice(ops);
        };
        // Decorations: var 10 -> binding 16, var 11 -> binding 64, var 12 -> binding 17.
        push(71, &[10, 33, 16]);
        push(71, &[11, 33, 64]);
        push(71, &[12, 33, 17]);
        // Types: 1 = uint, 2 = float, 3 = const 3u
        push(21, &[1, 32, 0]);
        push(22, &[2, 32]);
        push(43, &[1, 3, 3]);
        // OpTypeImage: result, sampled_type, dim, depth, arrayed, ms, sampled, format
        push(25, &[4, 1, 5, 0, 0, 0, 1, 0]); // Dim=Buffer, Sampled=1 (uniform texel buffer)
        push(25, &[5, 1, 5, 0, 0, 0, 2, 33]); // Dim=Buffer, Sampled=2 (storage texel buffer)
        push(25, &[6, 2, 1, 0, 0, 0, 1, 0]); // Dim=2D, Sampled=1 (ignored)
                                             // Arrays and pointers
        push(28, &[7, 4, 3]); // OpTypeArray(uniform texel buf, 3)
        push(28, &[8, 5, 3]); // OpTypeArray(storage texel buf, 3)
        push(32, &[9, 0, 7]); // ptr UniformConstant -> arr[3] uniform texel buf
        push(32, &[13, 0, 8]); // ptr UniformConstant -> arr[3] storage texel buf
        push(32, &[14, 0, 6]); // ptr UniformConstant -> scalar 2D sampled image
                               // Variables
        push(59, &[9, 10, 0]);
        push(59, &[13, 11, 0]);
        push(59, &[14, 12, 0]);

        let mut out = std::collections::BTreeMap::new();
        extract_texel_buffer_bindings_into(&spv, &mut out);
        assert_eq!(out.get(&16), Some(&false));
        assert_eq!(out.get(&64), Some(&true));
        assert_eq!(out.get(&17), None);
    }
}
