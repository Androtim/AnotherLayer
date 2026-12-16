//! One combined image sampler at set 0, binding 0, owned by the M2 draw.
use super::oracle_draw::{check, copy_region, OracleDraw};
use super::*;
use crate::oracle::{oracle_quad_texels, ORACLE_TEXTURE_SIZE};
use crate::render_graph as rg;

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorType.html
const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkAccessFlagBits.html
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x20;

pub(super) struct Texture {
    f: rg::GraphVkFns,
    pub image: VkImage,
    upload: VkBuffer,
    sampler: rg::VkSampler,
    pool: rg::VkDescriptorPool,
    set: rg::VkDescriptorSet,
    pub layout: rg::VkDescriptorSetLayout,
}

impl OracleDraw {
    pub(super) fn prepare_texture(&mut self, dev: &VulkanDevice) -> Result<(), AlError> {
        let side = ORACLE_TEXTURE_SIZE;
        let texels = oracle_quad_texels();
        if texels.len() != (side * side * 4) as usize {
            return Err(AlError::invalid_input(
                "rhi::vulkan",
                "invalid oracle texture size",
            ));
        }
        let upload = self.upload(dev, &texels)?;
        let image = self.image(
            dev,
            side,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let view = self.view(dev, image)?;
        // SAFETY: resolve the existing descriptor entry points on this same device.
        let f = unsafe { rg::GraphVkFns::load(dev)? };
        let texture = self.texture.insert(Texture {
            f,
            image,
            upload,
            sampler: VK_NULL_HANDLE,
            pool: VK_NULL_HANDLE,
            set: VK_NULL_HANDLE,
            layout: VK_NULL_HANDLE,
        });
        texture.create_descriptors(dev.device, view)
    }
}

impl Texture {
    fn create_descriptors(&mut self, d: VkDevice, view: VkImageView) -> Result<(), AlError> {
        // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkSamplerCreateInfo.html
        let info = rg::VkSamplerCreateInfo {
            s_type: rg::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: rg::VK_FILTER_NEAREST,
            min_filter: rg::VK_FILTER_NEAREST,
            mipmap_mode: rg::VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: rg::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_v: rg::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_w: rg::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy_enable: VK_FALSE,
            max_anisotropy: 1.0,
            compare_enable: VK_FALSE,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: VK_FALSE,
        };
        let binding = rg::VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
            p_immutable_samplers: ptr::null(),
        };
        let layout = rg::VkDescriptorSetLayoutCreateInfo {
            s_type: rg::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 1,
            p_bindings: &binding,
        };
        let size = rg::VkDescriptorPoolSize {
            ty: binding.descriptor_type,
            descriptor_count: 1,
        };
        let pool = rg::VkDescriptorPoolCreateInfo {
            s_type: rg::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &size,
        };
        // SAFETY: all pointed-to input data outlives each creation call.
        // Register handles only on success. The pool owns the single set.
        unsafe {
            let mut handle = VK_NULL_HANDLE;
            check(
                "vkCreateSampler",
                (self.f.create_sampler)(d, &info, ptr::null(), &mut handle),
            )?;
            self.sampler = handle;
            check(
                "vkCreateDescriptorSetLayout",
                (self.f.create_descriptor_set_layout)(d, &layout, ptr::null(), &mut handle),
            )?;
            self.layout = handle;
            check(
                "vkCreateDescriptorPool",
                (self.f.create_descriptor_pool)(d, &pool, ptr::null(), &mut handle),
            )?;
            self.pool = handle;
            let alloc = rg::VkDescriptorSetAllocateInfo {
                s_type: rg::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: self.pool,
                descriptor_set_count: 1,
                p_set_layouts: &self.layout,
            };
            check(
                "vkAllocateDescriptorSets",
                (self.f.allocate_descriptor_sets)(d, &alloc, &mut self.set),
            )?;
            let src = rg::VkDescriptorImageInfo {
                sampler: self.sampler,
                image_view: view,
                image_layout: rg::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let write = rg::VkWriteDescriptorSet {
                s_type: rg::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: self.set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: binding.descriptor_type,
                p_image_info: &src,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            };
            (self.f.update_descriptor_sets)(d, 1, &write, 0, ptr::null());
        }
        Ok(())
    }

    pub(super) fn record(
        &self,
        dev: &VulkanDevice,
        cmd: VkCommandBuffer,
        layout: VkPipelineLayout,
    ) {
        let f = &dev.device_fns;
        // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkImageMemoryBarrier.html
        let to_dst = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: self.image,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let to_sample = VkImageMemoryBarrier {
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            new_layout: rg::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            ..to_dst
        };
        // SAFETY: recording outside rendering on a single graphics queue. The
        // full staging buffer and one-mip image have identical extents. Set 0
        // matches the pipeline layout and stays live through the draw fence.
        unsafe {
            (f.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_dst,
            );
            (f.cmd_copy_buffer_to_image)(
                cmd,
                self.upload,
                self.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &copy_region(ORACLE_TEXTURE_SIZE),
            );
            (f.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_sample,
            );
            (self.f.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                layout,
                0,
                1,
                &self.set,
                0,
                ptr::null(),
            );
        }
    }

    pub(super) fn destroy(self, d: VkDevice) {
        // SAFETY: submission is retired or never started. Null handles from
        // partial creation are valid for these destroy calls.
        unsafe {
            (self.f.destroy_descriptor_pool)(d, self.pool, ptr::null());
            (self.f.destroy_descriptor_set_layout)(d, self.layout, ptr::null());
            (self.f.destroy_sampler)(d, self.sampler, ptr::null());
        }
    }
}
