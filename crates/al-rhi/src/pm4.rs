//! Binary PM4 GPU Command-Packet Decoder & Encoder (`M5` Stage 6).
//!
//! Built from scratch against public AMD GCN/RDNA PM4 Type-3 packet header
//! conventions:
//! `header = (3 << 30) | ((count - 1) << 16) | (opcode << 8) | shader_type`
//! where `count` is the number of payload `u32` words following the header word
//! (`1..=16384`, so total packet length in `u32` words is `1 + count`).
//!
//! Decodes real binary `&[u32]` packet streams directly into [`GuestCommandList`]
//! (`cmd_translate.rs`) and [`RenderGraph`] (`render_graph.rs`) with strict
//! bounds and malformed-stream validation.

use crate::cmd_translate::{
    validate_and_lower_command_list, GuestBarrier, GuestBufferDesc, GuestBufferId, GuestBufferRole,
    GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId, GuestImageRole,
    GuestPipelineDesc, GuestPipelineId, GuestResourceState, GuestResourceTarget,
    ValidatedCommandSchedule,
};
use crate::render_graph::{
    CompiledRenderGraph, GraphAccessState, GraphResourceId, PassKind, PassResourceAccess,
    RenderGraph,
};
use al_core::AlError;
use std::collections::BTreeMap;

/// PM4 Type-3 packet identifier in bits `[31:30]`.
pub const PM4_PACKET_TYPE_3: u32 = 3;

/// Graphics shader type bit (`0`).
pub const PM4_SHADER_TYPE_GRAPHICS: u8 = 0;
/// Compute shader type bit (`1`).
pub const PM4_SHADER_TYPE_COMPUTE: u8 = 1;

/// Public AMD GCN/RDNA PM4 Type-3 opcodes (`IT_*`).
pub const PM4_IT_NOP: u8 = 0x10;
pub const PM4_IT_DISPATCH_DIRECT: u8 = 0x15;
pub const PM4_IT_DISPATCH_INDIRECT: u8 = 0x16;
pub const PM4_IT_DRAW_INDEX_INDIRECT: u8 = 0x24;
pub const PM4_IT_INDEX_BASE: u8 = 0x26;
pub const PM4_IT_DRAW_INDEX_2: u8 = 0x27;
pub const PM4_IT_INDEX_TYPE: u8 = 0x2A;
pub const PM4_IT_DRAW_INDEX_INDIRECT_MULTI: u8 = 0x2C;
pub const PM4_IT_EVENT_WRITE: u8 = 0x46;
pub const PM4_IT_ACQUIRE_MEM: u8 = 0x58;
pub const PM4_IT_SET_CONTEXT_REG: u8 = 0x69;
pub const PM4_IT_SET_SH_REG: u8 = 0x76;

/// Maximum guest SH user-data root dwords (`64` dwords = `256 B`).
pub const PM4_MAX_USER_DATA_DWORDS: usize = 64;

/// SH register window for hot root user-data dwords (`0x0000..=0x003F`, 64 dwords = 256 B).
pub const SH_REG_USER_DATA_BASE: u16 = 0x0000;
/// SH register binding the active graphics or compute pipeline (`GuestPipelineId`).
pub const SH_REG_PIPELINE_ID: u16 = 0x0100;
/// SH register block (5 dwords): `[buf_id, offset_lo, offset_hi, vertex_count, stride_bytes]`.
pub const SH_REG_VERTEX_BUFFER_BASE: u16 = 0x0110;
/// SH register block (6 dwords): `[binding, buf_id, offset_lo, offset_hi, size_lo, size_hi]`.
pub const SH_REG_UBO_BASE: u16 = 0x0120;
/// SH register block (7 dwords): `[binding, buf_id, offset_lo, offset_hi, size_lo, size_hi, writable]`.
pub const SH_REG_STORAGE_BASE: u16 = 0x0130;
/// SH register block (2 dwords): `[binding, image_id]`.
pub const SH_REG_TEXTURE_BASE: u16 = 0x0140;

/// Context register block (`0x0200..=0x0208`) configuring render-pass attachments & clears.
pub const CTX_REG_COLOR_TARGET_ID: u16 = 0x0200;
pub const CTX_REG_DEPTH_TARGET_ID: u16 = 0x0201;
pub const CTX_REG_TARGET_WIDTH: u16 = 0x0202;
pub const CTX_REG_TARGET_HEIGHT: u16 = 0x0203;
pub const CTX_REG_CLEAR_COLOR_R: u16 = 0x0204;
pub const CTX_REG_CLEAR_COLOR_G: u16 = 0x0205;
pub const CTX_REG_CLEAR_COLOR_B: u16 = 0x0206;
pub const CTX_REG_CLEAR_COLOR_A: u16 = 0x0207;
pub const CTX_REG_CLEAR_DEPTH: u16 = 0x0208;
/// Context register control word: `1` begins a render pass, `0` ends the active render pass.
pub const CTX_REG_PASS_CONTROL: u16 = 0x020F;
/// Context register block (`0x0210..=0x0219`, 10 dwords): viewport (6 f32s) + scissor (4 ints).
pub const CTX_REG_VIEWPORT_SCISSOR_BASE: u16 = 0x0210;
/// Context register for pipeline blend state (`0=Opaque, 1=AlphaBlend, 2=Additive`).
pub const CTX_REG_BLEND_STATE: u16 = 0x0220;
/// Context register for depth/cull state bitmask (`bit0=depth_test, bit1=depth_write`).
pub const CTX_REG_DEPTH_STATE: u16 = 0x0221;

/// Minimum byte stride of a `VkDrawIndexedIndirectCommand` (`5 * 4 = 20 B`).
pub const INDIRECT_COMMAND_MIN_STRIDE_BYTES: u32 = 20;

/// Supported PM4 Type-3 packet opcodes decoded by `al-rhi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pm4Opcode {
    Nop,
    DispatchDirect,
    DispatchIndirect,
    DrawIndexIndirect,
    IndexBase,
    DrawIndex2,
    IndexType,
    DrawIndexIndirectMulti,
    EventWrite,
    AcquireMem,
    SetContextReg,
    SetShReg,
}

impl Pm4Opcode {
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            PM4_IT_NOP => Some(Self::Nop),
            PM4_IT_DISPATCH_DIRECT => Some(Self::DispatchDirect),
            PM4_IT_DISPATCH_INDIRECT => Some(Self::DispatchIndirect),
            PM4_IT_DRAW_INDEX_INDIRECT => Some(Self::DrawIndexIndirect),
            PM4_IT_INDEX_BASE => Some(Self::IndexBase),
            PM4_IT_DRAW_INDEX_2 => Some(Self::DrawIndex2),
            PM4_IT_INDEX_TYPE => Some(Self::IndexType),
            PM4_IT_DRAW_INDEX_INDIRECT_MULTI => Some(Self::DrawIndexIndirectMulti),
            PM4_IT_EVENT_WRITE => Some(Self::EventWrite),
            PM4_IT_ACQUIRE_MEM => Some(Self::AcquireMem),
            PM4_IT_SET_CONTEXT_REG => Some(Self::SetContextReg),
            PM4_IT_SET_SH_REG => Some(Self::SetShReg),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_raw(self) -> u8 {
        match self {
            Self::Nop => PM4_IT_NOP,
            Self::DispatchDirect => PM4_IT_DISPATCH_DIRECT,
            Self::DispatchIndirect => PM4_IT_DISPATCH_INDIRECT,
            Self::DrawIndexIndirect => PM4_IT_DRAW_INDEX_INDIRECT,
            Self::IndexBase => PM4_IT_INDEX_BASE,
            Self::DrawIndex2 => PM4_IT_DRAW_INDEX_2,
            Self::IndexType => PM4_IT_INDEX_TYPE,
            Self::DrawIndexIndirectMulti => PM4_IT_DRAW_INDEX_INDIRECT_MULTI,
            Self::EventWrite => PM4_IT_EVENT_WRITE,
            Self::AcquireMem => PM4_IT_ACQUIRE_MEM,
            Self::SetContextReg => PM4_IT_SET_CONTEXT_REG,
            Self::SetShReg => PM4_IT_SET_SH_REG,
        }
    }
}

/// Index element size configured by `IT_INDEX_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pm4IndexType {
    U16 = 0,
    U32 = 1,
}

impl Pm4IndexType {
    #[must_use]
    pub const fn stride_bytes(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// Synchronization event kind encoded in `IT_EVENT_WRITE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pm4EventKind {
    BottomOfPipeTs = 0,
    CacheFlushAndInv = 1,
    CsDone = 2,
    PsDone = 3,
}

/// Decoded PM4 Type-3 packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pm4PacketHeader {
    pub payload_dwords: usize,
    pub opcode: Pm4Opcode,
    pub shader_type: u8,
}

/// Encodes a PM4 Type-3 header word:
/// `(3 << 30) | ((count - 1) << 16) | (opcode << 8) | shader_type`.
pub fn encode_type3_header(
    payload_dwords: usize,
    opcode: Pm4Opcode,
    shader_type: u8,
) -> Result<u32, AlError> {
    if payload_dwords == 0 || payload_dwords > 16384 {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            format!("PM4 Type-3 payload_dwords {payload_dwords} out of range 1..=16384"),
        ));
    }
    if shader_type > 1 {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            format!("PM4 shader_type {shader_type} must be 0 (graphics) or 1 (compute)"),
        ));
    }
    let count_minus_one = (payload_dwords as u32) - 1;
    Ok((PM4_PACKET_TYPE_3 << 30)
        | ((count_minus_one & 0x3FFF) << 16)
        | (u32::from(opcode.to_raw()) << 8)
        | u32::from(shader_type))
}

/// Validates and decodes a PM4 Type-3 header word.
pub fn decode_type3_header(header: u32) -> Result<Pm4PacketHeader, AlError> {
    let pkt_type = header >> 30;
    if pkt_type != PM4_PACKET_TYPE_3 {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            format!("unsupported or corrupt PM4 packet type {pkt_type} (expected Type 3)"),
        ));
    }
    if (header & 0xFE) != 0 {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            format!("corrupt PM4 Type-3 reserved header bits in 0x{header:08x}"),
        ));
    }
    let payload_dwords = (((header >> 16) & 0x3FFF) + 1) as usize;
    let raw_op = ((header >> 8) & 0xFF) as u8;
    let opcode = Pm4Opcode::from_raw(raw_op).ok_or_else(|| {
        AlError::invalid_input(
            "rhi::pm4",
            format!("unknown PM4 Type-3 opcode 0x{raw_op:02x}"),
        )
    })?;
    let shader_type = (header & 0x1) as u8;
    Ok(Pm4PacketHeader {
        payload_dwords,
        opcode,
        shader_type,
    })
}

/// Packs a [`GuestResourceState`] into a 16-bit PM4 `ACQUIRE_MEM` state tag.
#[must_use]
pub const fn encode_resource_state_tag(state: GuestResourceState) -> u16 {
    match state {
        GuestResourceState::Undefined => 0,
        GuestResourceState::CopyDst => 1,
        GuestResourceState::CopySrc => 2,
        GuestResourceState::VertexBuffer => 3,
        GuestResourceState::IndexBuffer => 4,
        GuestResourceState::UniformBuffer => 5,
        GuestResourceState::IndirectBuffer => 6,
        GuestResourceState::ShaderRead => 7,
        GuestResourceState::StorageReadWrite => 8,
        GuestResourceState::ColorAttachment => 9,
        GuestResourceState::DepthAttachment => 10,
    }
}

/// Decodes a 16-bit PM4 `ACQUIRE_MEM` state tag back into [`GuestResourceState`].
pub const fn decode_resource_state_tag(tag: u16) -> Option<GuestResourceState> {
    match tag {
        0 => Some(GuestResourceState::Undefined),
        1 => Some(GuestResourceState::CopyDst),
        2 => Some(GuestResourceState::CopySrc),
        3 => Some(GuestResourceState::VertexBuffer),
        4 => Some(GuestResourceState::IndexBuffer),
        5 => Some(GuestResourceState::UniformBuffer),
        6 => Some(GuestResourceState::IndirectBuffer),
        7 => Some(GuestResourceState::ShaderRead),
        8 => Some(GuestResourceState::StorageReadWrite),
        9 => Some(GuestResourceState::ColorAttachment),
        10 => Some(GuestResourceState::DepthAttachment),
        _ => None,
    }
}

/// Resource descriptors known to the guest command processor while decoding a binary PM4 stream.
#[derive(Debug, Clone, Default)]
pub struct Pm4ResourceTable {
    pub buffers: BTreeMap<GuestBufferId, GuestBufferDesc>,
    pub images: BTreeMap<GuestImageId, GuestImageDesc>,
    pub pipelines: BTreeMap<GuestPipelineId, GuestPipelineDesc>,
}

impl Pm4ResourceTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_buffer(&mut self, id: GuestBufferId, desc: GuestBufferDesc) {
        self.buffers.insert(id, desc);
    }

    pub fn register_image(&mut self, id: GuestImageId, desc: GuestImageDesc) {
        self.images.insert(id, desc);
    }

    pub fn register_pipeline(&mut self, id: GuestPipelineId, desc: GuestPipelineDesc) {
        self.pipelines.insert(id, desc);
    }
}

/// Binary PM4 stream encoder producing `Vec<u32>` packets for tests and live verification.
#[derive(Debug, Clone, Default)]
pub struct Pm4StreamEncoder {
    words: Vec<u32>,
}

impl Pm4StreamEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    #[must_use]
    pub fn into_words(self) -> Vec<u32> {
        self.words
    }

    fn push_packet(
        &mut self,
        opcode: Pm4Opcode,
        shader_type: u8,
        payload: &[u32],
    ) -> Result<(), AlError> {
        let header = encode_type3_header(payload.len(), opcode, shader_type)?;
        self.words.push(header);
        self.words.extend_from_slice(payload);
        Ok(())
    }

    pub fn nop(&mut self, marker_words: &[u32]) -> Result<(), AlError> {
        if marker_words.is_empty() {
            self.push_packet(Pm4Opcode::Nop, PM4_SHADER_TYPE_GRAPHICS, &[0])
        } else {
            self.push_packet(Pm4Opcode::Nop, PM4_SHADER_TYPE_GRAPHICS, marker_words)
        }
    }

    pub fn set_sh_reg(
        &mut self,
        shader_type: u8,
        reg_offset: u16,
        values: &[u32],
    ) -> Result<(), AlError> {
        if values.is_empty() {
            return Err(AlError::invalid_input(
                "rhi::pm4",
                "SET_SH_REG requires at least one register value",
            ));
        }
        let mut payload = Vec::with_capacity(1 + values.len());
        payload.push(u32::from(reg_offset));
        payload.extend_from_slice(values);
        self.push_packet(Pm4Opcode::SetShReg, shader_type, &payload)
    }

    pub fn set_context_reg(&mut self, reg_offset: u16, values: &[u32]) -> Result<(), AlError> {
        if values.is_empty() {
            return Err(AlError::invalid_input(
                "rhi::pm4",
                "SET_CONTEXT_REG requires at least one register value",
            ));
        }
        let mut payload = Vec::with_capacity(1 + values.len());
        payload.push(u32::from(reg_offset));
        payload.extend_from_slice(values);
        self.push_packet(Pm4Opcode::SetContextReg, PM4_SHADER_TYPE_GRAPHICS, &payload)
    }

    pub fn acquire_mem_buffer(
        &mut self,
        id: GuestBufferId,
        offset: u64,
        size: u64,
        before: GuestResourceState,
        after: GuestResourceState,
    ) -> Result<(), AlError> {
        let target_word = id.0 & 0x3FFF_FFFF;
        let packed_states = u32::from(encode_resource_state_tag(before))
            | (u32::from(encode_resource_state_tag(after)) << 16);
        self.push_packet(
            Pm4Opcode::AcquireMem,
            PM4_SHADER_TYPE_GRAPHICS,
            &[
                target_word,
                offset as u32,
                (offset >> 32) as u32,
                size as u32,
                (size >> 32) as u32,
                packed_states,
            ],
        )
    }

    pub fn acquire_mem_image(
        &mut self,
        id: GuestImageId,
        is_depth: bool,
        before: GuestResourceState,
        after: GuestResourceState,
    ) -> Result<(), AlError> {
        let target_word =
            (1u32 << 31) | (if is_depth { 1u32 << 30 } else { 0 }) | (id.0 & 0x3FFF_FFFF);
        let packed_states = u32::from(encode_resource_state_tag(before))
            | (u32::from(encode_resource_state_tag(after)) << 16);
        self.push_packet(
            Pm4Opcode::AcquireMem,
            PM4_SHADER_TYPE_GRAPHICS,
            &[target_word, 0, 0, 0, 0, packed_states],
        )
    }

    pub fn event_write(&mut self, kind: Pm4EventKind, tag: u32) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::EventWrite,
            PM4_SHADER_TYPE_GRAPHICS,
            &[kind as u32, tag],
        )
    }

    pub fn index_type(&mut self, ty: Pm4IndexType) -> Result<(), AlError> {
        self.push_packet(Pm4Opcode::IndexType, PM4_SHADER_TYPE_GRAPHICS, &[ty as u32])
    }

    pub fn index_base(
        &mut self,
        buffer: GuestBufferId,
        offset: u64,
        index_count: u32,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::IndexBase,
            PM4_SHADER_TYPE_GRAPHICS,
            &[buffer.0, offset as u32, (offset >> 32) as u32, index_count],
        )
    }

    pub fn draw_index_2(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::DrawIndex2,
            PM4_SHADER_TYPE_GRAPHICS,
            &[
                index_count,
                instance_count,
                first_index,
                vertex_offset as u32,
                first_instance,
            ],
        )
    }

    pub fn draw_index_indirect(
        &mut self,
        indirect_buffer: GuestBufferId,
        offset: u64,
        stride: u32,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::DrawIndexIndirect,
            PM4_SHADER_TYPE_GRAPHICS,
            &[
                indirect_buffer.0,
                offset as u32,
                (offset >> 32) as u32,
                stride,
            ],
        )
    }

    pub fn draw_index_indirect_multi(
        &mut self,
        indirect_buffer: GuestBufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::DrawIndexIndirectMulti,
            PM4_SHADER_TYPE_GRAPHICS,
            &[
                indirect_buffer.0,
                offset as u32,
                (offset >> 32) as u32,
                draw_count,
                stride,
            ],
        )
    }

    pub fn dispatch_direct(
        &mut self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::DispatchDirect,
            PM4_SHADER_TYPE_COMPUTE,
            &[group_count_x, group_count_y, group_count_z, 1],
        )
    }

    pub fn dispatch_indirect(
        &mut self,
        indirect_buffer: GuestBufferId,
        offset: u64,
    ) -> Result<(), AlError> {
        self.push_packet(
            Pm4Opcode::DispatchIndirect,
            PM4_SHADER_TYPE_COMPUTE,
            &[indirect_buffer.0, offset as u32, (offset >> 32) as u32],
        )
    }

    /// Convenience helper emitting a contiguous `SET_CONTEXT_REG` viewport+scissor packet.
    #[allow(clippy::too_many_arguments)]
    pub fn set_viewport_scissor(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
        scissor_x: i32,
        scissor_y: i32,
        scissor_w: u32,
        scissor_h: u32,
    ) -> Result<(), AlError> {
        self.set_context_reg(
            CTX_REG_VIEWPORT_SCISSOR_BASE,
            &[
                x.to_bits(),
                y.to_bits(),
                width.to_bits(),
                height.to_bits(),
                min_depth.to_bits(),
                max_depth.to_bits(),
                scissor_x as u32,
                scissor_y as u32,
                scissor_w,
                scissor_h,
            ],
        )
    }
}

/// Decoded PM4 indirect draw reference captured from `DRAW_INDEX_INDIRECT[_MULTI]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pm4IndirectDrawRecord {
    pub buffer: GuestBufferId,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

/// Decoded PM4 indirect compute dispatch reference captured from `DISPATCH_INDIRECT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pm4IndirectDispatchRecord {
    pub buffer: GuestBufferId,
    pub offset: u64,
}

/// Output of decoding a binary `&[u32]` PM4 command stream into both [`GuestCommandList`]
/// and [`RenderGraph`].
#[derive(Debug)]
pub struct Pm4DecodeOutput {
    pub command_list: GuestCommandList,
    pub schedule: ValidatedCommandSchedule,
    pub render_graph: RenderGraph,
    pub compiled_graph: CompiledRenderGraph,
    pub packet_count: usize,
    pub dwords_consumed: usize,
    pub nop_count: usize,
    pub sh_reg_writes: usize,
    pub context_reg_writes: usize,
    pub barriers_decoded: usize,
    pub events_decoded: usize,
    pub graphics_user_data: Vec<u32>,
    pub compute_user_data: Vec<u32>,
    pub active_blend_state: u32,
    pub active_depth_state: u32,
    pub indirect_draws: Vec<Pm4IndirectDrawRecord>,
    pub indirect_dispatches: Vec<Pm4IndirectDispatchRecord>,
}

fn guest_state_to_graph_access(
    state: GuestResourceState,
    _role: Option<GuestBufferRole>,
) -> GraphAccessState {
    match state {
        GuestResourceState::Undefined | GuestResourceState::CopyDst => GraphAccessState::Undefined,
        GuestResourceState::CopySrc => GraphAccessState::TransferSrc,
        GuestResourceState::IndirectBuffer => GraphAccessState::IndirectRead,
        GuestResourceState::StorageReadWrite => GraphAccessState::ComputeWrite,
        GuestResourceState::ColorAttachment => GraphAccessState::ColorAttachmentWrite,
        GuestResourceState::DepthAttachment => GraphAccessState::DepthAttachmentWrite,
        GuestResourceState::VertexBuffer
        | GuestResourceState::IndexBuffer
        | GuestResourceState::UniformBuffer
        | GuestResourceState::ShaderRead => GraphAccessState::FragmentShaderRead,
    }
}

fn image_role_is_depth(role: GuestImageRole) -> bool {
    matches!(role, GuestImageRole::DepthTarget)
}

struct PassBuilder {
    name: String,
    kind: PassKind,
    accesses: Vec<PassResourceAccess>,
}

/// Decodes a raw binary `&[u32]` AMD PM4 Type-3 command-packet stream into a validated
/// [`GuestCommandList`] and compiled [`RenderGraph`].
pub fn decode_pm4_stream(
    stream: &[u32],
    resources: &Pm4ResourceTable,
) -> Result<Pm4DecodeOutput, AlError> {
    if stream.is_empty() {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            "cannot decode empty PM4 binary stream",
        ));
    }

    let mut cmd_list = GuestCommandList::new();
    for (&id, &desc) in &resources.buffers {
        cmd_list.register_buffer(id, desc);
    }
    for (&id, &desc) in &resources.images {
        cmd_list.register_image(id, desc);
    }
    for (&id, &desc) in &resources.pipelines {
        cmd_list.register_pipeline(id, desc);
    }

    let mut render_graph = RenderGraph::new();
    let mut graph_buffers: BTreeMap<GuestBufferId, GraphResourceId> = BTreeMap::new();
    let mut graph_images: BTreeMap<GuestImageId, GraphResourceId> = BTreeMap::new();
    for (&id, &desc) in &resources.buffers {
        let gid = render_graph.add_buffer(format!("pm4_buf_{}", id.0), desc.size_bytes.max(1));
        graph_buffers.insert(id, gid);
    }
    for (&id, &desc) in &resources.images {
        let gid = if image_role_is_depth(desc.role) {
            render_graph.add_depth_image(
                format!("pm4_depth_{}", id.0),
                desc.width.max(1),
                desc.height.max(1),
            )
        } else {
            render_graph.add_color_image(
                format!("pm4_color_{}", id.0),
                desc.width.max(1),
                desc.height.max(1),
            )
        };
        graph_images.insert(id, gid);
    }

    let mut graphics_user_data = vec![0u32; PM4_MAX_USER_DATA_DWORDS];
    let mut compute_user_data = vec![0u32; PM4_MAX_USER_DATA_DWORDS];

    let mut index_type = Pm4IndexType::U16;
    let mut bound_index_count: Option<u32> = None;

    let mut color_target_id: Option<GuestImageId> = None;
    let mut depth_target_id: Option<GuestImageId> = None;
    let mut target_width: u32 = 0;
    let mut target_height: u32 = 0;
    let mut clear_color = [0.0f32; 4];
    let mut clear_depth = 1.0f32;
    let mut active_blend_state = 0u32;
    let mut active_depth_state = 0u32;

    let mut viewport = [0.0f32; 6];
    let mut scissor = [0u32; 4];

    let mut active_gfx_pass: Option<PassBuilder> = None;
    let mut completed_passes: Vec<PassBuilder> = Vec::new();
    let mut pending_compute_accesses: Vec<PassResourceAccess> = Vec::new();
    let mut pending_gfx_accesses: Vec<PassResourceAccess> = Vec::new();

    let mut packet_count = 0usize;
    let mut nop_count = 0usize;
    let mut sh_reg_writes = 0usize;
    let mut context_reg_writes = 0usize;
    let mut barriers_decoded = 0usize;
    let mut events_decoded = 0usize;
    let mut indirect_draws = Vec::new();
    let mut indirect_dispatches = Vec::new();

    let mut cursor = 0usize;
    while cursor < stream.len() {
        let hdr = decode_type3_header(stream[cursor])?;
        let next_cursor = cursor
            .checked_add(1)
            .and_then(|v| v.checked_add(hdr.payload_dwords))
            .ok_or_else(|| {
                AlError::invalid_input("rhi::pm4", "PM4 packet length integer overflow")
            })?;
        if next_cursor > stream.len() {
            return Err(AlError::invalid_input(
                "rhi::pm4",
                format!(
                    "truncated PM4 packet at word {cursor}: requires {} payload dwords, only {} remain",
                    hdr.payload_dwords,
                    stream.len() - cursor - 1
                ),
            ));
        }
        let payload = &stream[cursor + 1..next_cursor];
        packet_count += 1;

        match hdr.opcode {
            Pm4Opcode::Nop => {
                nop_count += 1;
            }
            Pm4Opcode::SetShReg => {
                if payload.len() < 2 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "SET_SH_REG requires at least 2 payload dwords",
                    ));
                }
                let reg_off = (payload[0] & 0xFFFF) as u16;
                let vals = &payload[1..];
                sh_reg_writes += vals.len();

                if usize::from(reg_off) + vals.len() <= PM4_MAX_USER_DATA_DWORDS {
                    let dst = if hdr.shader_type == PM4_SHADER_TYPE_COMPUTE {
                        &mut compute_user_data
                    } else {
                        &mut graphics_user_data
                    };
                    let start = usize::from(reg_off);
                    dst[start..start + vals.len()].copy_from_slice(vals);
                } else if reg_off == SH_REG_PIPELINE_ID {
                    let pid = GuestPipelineId(vals[0]);
                    if !resources.pipelines.contains_key(&pid) {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!("SET_SH_REG references unregistered pipeline {}", pid.0),
                        ));
                    }
                    if hdr.shader_type == PM4_SHADER_TYPE_COMPUTE {
                        cmd_list.push(GuestCommand::BindComputePipeline(pid));
                    } else {
                        cmd_list.push(GuestCommand::BindGraphicsPipeline(pid));
                    }
                } else if reg_off == SH_REG_VERTEX_BUFFER_BASE {
                    if vals.len() < 5 {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            "SET_SH_REG vertex buffer block requires 5 dwords",
                        ));
                    }
                    let buf = GuestBufferId(vals[0]);
                    let desc = resources.buffers.get(&buf).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::pm4",
                            format!("SET_SH_REG references unregistered vertex buffer {}", buf.0),
                        )
                    })?;
                    let offset = u64::from(vals[1]) | (u64::from(vals[2]) << 32);
                    let vertex_count = vals[3];
                    let stride_bytes = vals[4];
                    let span = u64::from(vertex_count).saturating_mul(u64::from(stride_bytes));
                    if !matches!(offset.checked_add(span), Some(end) if end <= desc.size_bytes) {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "vertex buffer {} range [{}..+{}] exceeds buffer size {}",
                                buf.0, offset, span, desc.size_bytes
                            ),
                        ));
                    }
                    cmd_list.push(GuestCommand::BindVertexBuffer {
                        slot: 0,
                        buffer: buf,
                        offset,
                        vertex_count,
                        stride_bytes,
                    });
                    if let Some(&gid) = graph_buffers.get(&buf) {
                        pending_gfx_accesses.push(PassResourceAccess {
                            resource: gid,
                            access: GraphAccessState::FragmentShaderRead,
                        });
                    }
                } else if reg_off == SH_REG_UBO_BASE {
                    if vals.len() < 6 {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            "SET_SH_REG UBO block requires 6 dwords",
                        ));
                    }
                    let binding = vals[0];
                    let buf = GuestBufferId(vals[1]);
                    let desc = resources.buffers.get(&buf).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::pm4",
                            format!("SET_SH_REG references unregistered UBO {}", buf.0),
                        )
                    })?;
                    let offset = u64::from(vals[2]) | (u64::from(vals[3]) << 32);
                    let size_bytes = u64::from(vals[4]) | (u64::from(vals[5]) << 32);
                    if !matches!(offset.checked_add(size_bytes), Some(end) if end <= desc.size_bytes)
                    {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "UBO {} range [{}..+{}] exceeds buffer size {}",
                                buf.0, offset, size_bytes, desc.size_bytes
                            ),
                        ));
                    }
                    cmd_list.push(GuestCommand::BindUniformBuffer {
                        binding,
                        buffer: buf,
                        offset,
                        size_bytes,
                    });
                    if let Some(&gid) = graph_buffers.get(&buf) {
                        let target = if hdr.shader_type == PM4_SHADER_TYPE_COMPUTE {
                            &mut pending_compute_accesses
                        } else {
                            &mut pending_gfx_accesses
                        };
                        target.push(PassResourceAccess {
                            resource: gid,
                            access: GraphAccessState::FragmentShaderRead,
                        });
                    }
                } else if reg_off == SH_REG_STORAGE_BASE {
                    if vals.len() < 7 {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            "SET_SH_REG storage buffer block requires 7 dwords",
                        ));
                    }
                    let binding = vals[0];
                    let buf = GuestBufferId(vals[1]);
                    let desc = resources.buffers.get(&buf).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "SET_SH_REG references unregistered storage buffer {}",
                                buf.0
                            ),
                        )
                    })?;
                    let offset = u64::from(vals[2]) | (u64::from(vals[3]) << 32);
                    let size_bytes = u64::from(vals[4]) | (u64::from(vals[5]) << 32);
                    let writable = vals[6] != 0;
                    if !matches!(offset.checked_add(size_bytes), Some(end) if end <= desc.size_bytes)
                    {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "storage buffer {} range [{}..+{}] exceeds buffer size {}",
                                buf.0, offset, size_bytes, desc.size_bytes
                            ),
                        ));
                    }
                    cmd_list.push(GuestCommand::BindStorageBuffer {
                        binding,
                        buffer: buf,
                        offset,
                        size_bytes,
                        writable,
                    });
                    if let Some(&gid) = graph_buffers.get(&buf) {
                        let st = if writable {
                            GraphAccessState::ComputeWrite
                        } else {
                            GraphAccessState::FragmentShaderRead
                        };
                        let target = if hdr.shader_type == PM4_SHADER_TYPE_COMPUTE {
                            &mut pending_compute_accesses
                        } else {
                            &mut pending_gfx_accesses
                        };
                        target.push(PassResourceAccess {
                            resource: gid,
                            access: st,
                        });
                    }
                } else if reg_off == SH_REG_TEXTURE_BASE {
                    if vals.len() < 2 {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            "SET_SH_REG texture block requires 2 dwords",
                        ));
                    }
                    let binding = vals[0];
                    let img = GuestImageId(vals[1]);
                    if !resources.images.contains_key(&img) {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!("SET_SH_REG references unregistered image {}", img.0),
                        ));
                    }
                    cmd_list.push(GuestCommand::BindTexture2d {
                        binding,
                        image: img,
                    });
                    if let Some(&gid) = graph_images.get(&img) {
                        pending_gfx_accesses.push(PassResourceAccess {
                            resource: gid,
                            access: GraphAccessState::FragmentShaderRead,
                        });
                    }
                } else {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!("unsupported SH register offset 0x{reg_off:04x}"),
                    ));
                }
            }
            Pm4Opcode::SetContextReg => {
                if payload.len() < 2 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "SET_CONTEXT_REG requires at least 2 payload dwords",
                    ));
                }
                let reg_off = (payload[0] & 0xFFFF) as u16;
                let vals = &payload[1..];
                context_reg_writes += vals.len();

                if reg_off == CTX_REG_VIEWPORT_SCISSOR_BASE && vals.len() == 10 {
                    for (i, &w) in vals[0..6].iter().enumerate() {
                        viewport[i] = f32::from_bits(w);
                    }
                    scissor.copy_from_slice(&vals[6..10]);
                    cmd_list.push(GuestCommand::SetViewportScissor {
                        x: viewport[0],
                        y: viewport[1],
                        width: viewport[2],
                        height: viewport[3],
                        min_depth: viewport[4],
                        max_depth: viewport[5],
                        scissor_x: scissor[0] as i32,
                        scissor_y: scissor[1] as i32,
                        scissor_w: scissor[2],
                        scissor_h: scissor[3],
                    });
                } else {
                    for (idx, &val) in vals.iter().enumerate() {
                        let r = u16::try_from(idx)
                            .ok()
                            .and_then(|off| reg_off.checked_add(off))
                            .ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::pm4",
                                    format!(
                                        "SET_CONTEXT_REG offset overflow at base 0x{reg_off:04x} + {idx}"
                                    ),
                                )
                            })?;
                        match r {
                            CTX_REG_COLOR_TARGET_ID => {
                                let id = GuestImageId(val);
                                if !resources.images.contains_key(&id) {
                                    return Err(AlError::invalid_input(
                                        "rhi::pm4",
                                        format!("unregistered color target {}", id.0),
                                    ));
                                }
                                color_target_id = Some(id);
                            }
                            CTX_REG_DEPTH_TARGET_ID => {
                                if val == u32::MAX {
                                    depth_target_id = None;
                                } else {
                                    let id = GuestImageId(val);
                                    if !resources.images.contains_key(&id) {
                                        return Err(AlError::invalid_input(
                                            "rhi::pm4",
                                            format!("unregistered depth target {}", id.0),
                                        ));
                                    }
                                    depth_target_id = Some(id);
                                }
                            }
                            CTX_REG_TARGET_WIDTH => target_width = val,
                            CTX_REG_TARGET_HEIGHT => target_height = val,
                            CTX_REG_CLEAR_COLOR_R => clear_color[0] = f32::from_bits(val),
                            CTX_REG_CLEAR_COLOR_G => clear_color[1] = f32::from_bits(val),
                            CTX_REG_CLEAR_COLOR_B => clear_color[2] = f32::from_bits(val),
                            CTX_REG_CLEAR_COLOR_A => clear_color[3] = f32::from_bits(val),
                            CTX_REG_CLEAR_DEPTH => clear_depth = f32::from_bits(val),
                            CTX_REG_BLEND_STATE => active_blend_state = val,
                            CTX_REG_DEPTH_STATE => active_depth_state = val,
                            CTX_REG_PASS_CONTROL => {
                                if val == 1 {
                                    let ct = color_target_id.ok_or_else(|| {
                                        AlError::invalid_input(
                                            "rhi::pm4",
                                            "CTX_REG_PASS_CONTROL(begin) without color target",
                                        )
                                    })?;
                                    if active_gfx_pass.is_some() {
                                        return Err(AlError::invalid_input(
                                            "rhi::pm4",
                                            "nested PM4 render pass begin without EndRenderPass",
                                        ));
                                    }
                                    cmd_list.push(GuestCommand::BeginRenderPass {
                                        color_target: ct,
                                        depth_target: depth_target_id,
                                        clear_color,
                                        clear_depth,
                                        width: target_width,
                                        height: target_height,
                                    });
                                    let mut accesses = std::mem::take(&mut pending_gfx_accesses);
                                    if let Some(&cgid) = graph_images.get(&ct) {
                                        accesses.push(PassResourceAccess {
                                            resource: cgid,
                                            access: GraphAccessState::ColorAttachmentWrite,
                                        });
                                    }
                                    if let Some(dt) = depth_target_id {
                                        if let Some(&dgid) = graph_images.get(&dt) {
                                            accesses.push(PassResourceAccess {
                                                resource: dgid,
                                                access: GraphAccessState::DepthAttachmentWrite,
                                            });
                                        }
                                    }
                                    active_gfx_pass = Some(PassBuilder {
                                        name: format!("pm4_gfx_pass_{}", completed_passes.len()),
                                        kind: PassKind::Graphics,
                                        accesses,
                                    });
                                } else if val == 0 {
                                    cmd_list.push(GuestCommand::EndRenderPass);
                                    let mut pass = active_gfx_pass.take().ok_or_else(|| {
                                        AlError::invalid_input(
                                            "rhi::pm4",
                                            "CTX_REG_PASS_CONTROL(end) without active render pass",
                                        )
                                    })?;
                                    pass.accesses.append(&mut pending_gfx_accesses);
                                    completed_passes.push(pass);
                                } else {
                                    return Err(AlError::invalid_input(
                                        "rhi::pm4",
                                        format!("invalid CTX_REG_PASS_CONTROL value {val}"),
                                    ));
                                }
                            }
                            _ => {
                                return Err(AlError::invalid_input(
                                    "rhi::pm4",
                                    format!("unsupported context register offset 0x{r:04x}"),
                                ));
                            }
                        }
                    }
                }
            }
            Pm4Opcode::AcquireMem => {
                if payload.len() != 6 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "ACQUIRE_MEM expects 6 payload dwords, got {}",
                            payload.len()
                        ),
                    ));
                }
                let target_word = payload[0];
                let is_image = (target_word >> 31) != 0;
                let is_depth = ((target_word >> 30) & 1) != 0;
                let raw_id = target_word & 0x3FFF_FFFF;
                let offset = u64::from(payload[1]) | (u64::from(payload[2]) << 32);
                let size = u64::from(payload[3]) | (u64::from(payload[4]) << 32);
                let before_tag = (payload[5] & 0xFFFF) as u16;
                let after_tag = (payload[5] >> 16) as u16;

                let before = decode_resource_state_tag(before_tag).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!("invalid ACQUIRE_MEM before-state tag {before_tag}"),
                    )
                })?;
                let after = decode_resource_state_tag(after_tag).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!("invalid ACQUIRE_MEM after-state tag {after_tag}"),
                    )
                })?;

                let target = if is_image {
                    let img_id = GuestImageId(raw_id);
                    if !resources.images.contains_key(&img_id) {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!("ACQUIRE_MEM references unregistered image {raw_id}"),
                        ));
                    }
                    GuestResourceTarget::Image {
                        id: img_id,
                        is_depth,
                    }
                } else {
                    let buf_id = GuestBufferId(raw_id);
                    let desc = resources.buffers.get(&buf_id).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::pm4",
                            format!("ACQUIRE_MEM references unregistered buffer {raw_id}"),
                        )
                    })?;
                    if size == 0
                        || !matches!(offset.checked_add(size), Some(end) if end <= desc.size_bytes)
                    {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "ACQUIRE_MEM buffer {raw_id} range [{}..+{}] out of bounds (size={})",
                                offset, size, desc.size_bytes
                            ),
                        ));
                    }
                    if let Some(&gid) = graph_buffers.get(&buf_id) {
                        let ga = guest_state_to_graph_access(after, Some(desc.role));
                        if ga != GraphAccessState::Undefined {
                            pending_gfx_accesses.push(PassResourceAccess {
                                resource: gid,
                                access: ga,
                            });
                        }
                    }
                    GuestResourceTarget::Buffer {
                        id: buf_id,
                        offset,
                        size,
                    }
                };

                cmd_list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
                    target,
                    before,
                    after,
                }]));
                barriers_decoded += 1;
            }
            Pm4Opcode::EventWrite => {
                if payload.len() < 2 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "EVENT_WRITE requires at least 2 payload dwords",
                    ));
                }
                if payload[0] > Pm4EventKind::PsDone as u32 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!("unknown PM4 EVENT_WRITE kind {}", payload[0]),
                    ));
                }
                events_decoded += 1;
            }
            Pm4Opcode::IndexType => {
                if payload.len() != 1 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "INDEX_TYPE requires 1 payload dword",
                    ));
                }
                index_type = match payload[0] {
                    0 => Pm4IndexType::U16,
                    1 => Pm4IndexType::U32,
                    other => {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!("invalid PM4 INDEX_TYPE {other}"),
                        ));
                    }
                };
            }
            Pm4Opcode::IndexBase => {
                if payload.len() != 4 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "INDEX_BASE requires 4 payload dwords",
                    ));
                }
                let buf = GuestBufferId(payload[0]);
                let desc = resources.buffers.get(&buf).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!("INDEX_BASE references unregistered buffer {}", buf.0),
                    )
                })?;
                let offset = u64::from(payload[1]) | (u64::from(payload[2]) << 32);
                let index_count = payload[3];
                let byte_span = u64::from(index_count).saturating_mul(index_type.stride_bytes());
                if !matches!(offset.checked_add(byte_span), Some(end) if end <= desc.size_bytes) {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "INDEX_BASE buffer {} range [{}..+{}] exceeds buffer size {}",
                            buf.0, offset, byte_span, desc.size_bytes
                        ),
                    ));
                }
                bound_index_count = Some(index_count);
                cmd_list.push(GuestCommand::BindIndexBuffer {
                    buffer: buf,
                    offset,
                    index_count,
                });
                if let Some(&gid) = graph_buffers.get(&buf) {
                    pending_gfx_accesses.push(PassResourceAccess {
                        resource: gid,
                        access: GraphAccessState::FragmentShaderRead,
                    });
                }
            }
            Pm4Opcode::DrawIndex2 => {
                if payload.len() != 5 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "DRAW_INDEX_2 requires 5 payload dwords",
                    ));
                }
                let index_count = payload[0];
                let instance_count = payload[1];
                let first_index = payload[2];
                let vertex_offset = payload[3] as i32;
                let first_instance = payload[4];
                if let Some(bound_cnt) = bound_index_count {
                    if u64::from(first_index) + u64::from(index_count) > u64::from(bound_cnt) {
                        return Err(AlError::invalid_input(
                            "rhi::pm4",
                            format!(
                                "DRAW_INDEX_2 range {first_index}..+{index_count} exceeds bound index_count {bound_cnt}"
                            ),
                        ));
                    }
                }
                cmd_list.push(GuestCommand::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                });
            }
            Pm4Opcode::DrawIndexIndirect => {
                if payload.len() != 4 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "DRAW_INDEX_INDIRECT requires 4 payload dwords",
                    ));
                }
                let buf = GuestBufferId(payload[0]);
                let desc = resources.buffers.get(&buf).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DRAW_INDEX_INDIRECT references unregistered buffer {}",
                            buf.0
                        ),
                    )
                })?;
                let offset = u64::from(payload[1]) | (u64::from(payload[2]) << 32);
                let stride = payload[3];
                if stride < INDIRECT_COMMAND_MIN_STRIDE_BYTES {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!("DRAW_INDEX_INDIRECT stride {stride} < {INDIRECT_COMMAND_MIN_STRIDE_BYTES}"),
                    ));
                }
                if !matches!(
                    offset.checked_add(u64::from(stride)),
                    Some(end) if end <= desc.size_bytes
                ) {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DRAW_INDEX_INDIRECT buffer {} range [{}..+{}] exceeds buffer size {}",
                            buf.0, offset, stride, desc.size_bytes
                        ),
                    ));
                }
                indirect_draws.push(Pm4IndirectDrawRecord {
                    buffer: buf,
                    offset,
                    draw_count: 1,
                    stride,
                });
                cmd_list.push(GuestCommand::DrawIndexedIndirect {
                    indirect_buffer: buf,
                    offset,
                    draw_count: 1,
                    stride,
                });
                if let Some(&gid) = graph_buffers.get(&buf) {
                    if let Some(pass) = active_gfx_pass.as_mut() {
                        pass.accesses.push(PassResourceAccess {
                            resource: gid,
                            access: GraphAccessState::IndirectRead,
                        });
                    }
                }
            }
            Pm4Opcode::DrawIndexIndirectMulti => {
                if payload.len() != 5 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "DRAW_INDEX_INDIRECT_MULTI requires 5 payload dwords",
                    ));
                }
                let buf = GuestBufferId(payload[0]);
                let desc = resources.buffers.get(&buf).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DRAW_INDEX_INDIRECT_MULTI references unregistered buffer {}",
                            buf.0
                        ),
                    )
                })?;
                let offset = u64::from(payload[1]) | (u64::from(payload[2]) << 32);
                let draw_count = payload[3];
                let stride = payload[4];
                if draw_count == 0 || stride < INDIRECT_COMMAND_MIN_STRIDE_BYTES {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DRAW_INDEX_INDIRECT_MULTI invalid draw_count={draw_count} stride={stride}"
                        ),
                    ));
                }
                let span = u64::from(draw_count).saturating_mul(u64::from(stride));
                if !matches!(offset.checked_add(span), Some(end) if end <= desc.size_bytes) {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DRAW_INDEX_INDIRECT_MULTI buffer {} range [{}..+{}] exceeds buffer size {}",
                            buf.0, offset, span, desc.size_bytes
                        ),
                    ));
                }
                indirect_draws.push(Pm4IndirectDrawRecord {
                    buffer: buf,
                    offset,
                    draw_count,
                    stride,
                });
                cmd_list.push(GuestCommand::DrawIndexedIndirect {
                    indirect_buffer: buf,
                    offset,
                    draw_count,
                    stride,
                });
                if let Some(&gid) = graph_buffers.get(&buf) {
                    if let Some(pass) = active_gfx_pass.as_mut() {
                        pass.accesses.push(PassResourceAccess {
                            resource: gid,
                            access: GraphAccessState::IndirectRead,
                        });
                    }
                }
            }
            Pm4Opcode::DispatchDirect => {
                if payload.len() != 4 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "DISPATCH_DIRECT requires 4 payload dwords",
                    ));
                }
                let gx = payload[0];
                let gy = payload[1];
                let gz = payload[2];
                if gx == 0 || gy == 0 || gz == 0 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!("DISPATCH_DIRECT dimensions must be non-zero ({gx}, {gy}, {gz})"),
                    ));
                }
                cmd_list.push(GuestCommand::DispatchCompute {
                    group_count_x: gx,
                    group_count_y: gy,
                    group_count_z: gz,
                });
                let accesses = std::mem::take(&mut pending_compute_accesses);
                completed_passes.push(PassBuilder {
                    name: format!("pm4_compute_pass_{}", completed_passes.len()),
                    kind: PassKind::Compute,
                    accesses,
                });
            }
            Pm4Opcode::DispatchIndirect => {
                if payload.len() != 3 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        "DISPATCH_INDIRECT requires 3 payload dwords",
                    ));
                }
                let buf = GuestBufferId(payload[0]);
                let desc = resources.buffers.get(&buf).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::pm4",
                        format!("DISPATCH_INDIRECT references unregistered buffer {}", buf.0),
                    )
                })?;
                let offset = u64::from(payload[1]) | (u64::from(payload[2]) << 32);
                if (offset % 4) != 0 {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!("DISPATCH_INDIRECT offset {offset} must be 4-byte aligned"),
                    ));
                }
                if !matches!(offset.checked_add(12), Some(end) if end <= desc.size_bytes) {
                    return Err(AlError::invalid_input(
                        "rhi::pm4",
                        format!(
                            "DISPATCH_INDIRECT buffer {} range [{}..+12] exceeds buffer size {}",
                            buf.0, offset, desc.size_bytes
                        ),
                    ));
                }
                indirect_dispatches.push(Pm4IndirectDispatchRecord {
                    buffer: buf,
                    offset,
                });
                cmd_list.push(GuestCommand::DispatchIndirect {
                    indirect_buffer: buf,
                    offset,
                });
                let mut accesses = std::mem::take(&mut pending_compute_accesses);
                if let Some(&gid) = graph_buffers.get(&buf) {
                    accesses.push(PassResourceAccess {
                        resource: gid,
                        access: GraphAccessState::IndirectRead,
                    });
                }
                completed_passes.push(PassBuilder {
                    name: format!("pm4_compute_indirect_pass_{}", completed_passes.len()),
                    kind: PassKind::Compute,
                    accesses,
                });
            }
        }

        cursor = next_cursor;
    }

    if active_gfx_pass.is_some() {
        return Err(AlError::invalid_input(
            "rhi::pm4",
            "PM4 stream terminated inside an unclosed render pass",
        ));
    }

    let schedule = validate_and_lower_command_list(&cmd_list)?;

    for pass in completed_passes {
        // Deduplicate accesses per resource within the same pass keeping the strongest access.
        let mut dedup: BTreeMap<GraphResourceId, GraphAccessState> = BTreeMap::new();
        for acc in pass.accesses {
            dedup
                .entry(acc.resource)
                .and_modify(|existing| {
                    if acc.access.is_write() && !existing.is_write() {
                        *existing = acc.access;
                    }
                })
                .or_insert(acc.access);
        }
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for (resource, access) in dedup {
            let entry = PassResourceAccess { resource, access };
            if access.is_write() {
                writes.push(entry);
            } else {
                reads.push(entry);
            }
        }
        let _ = render_graph.add_pass(pass.name, pass.kind, reads, writes, Vec::new());
    }

    if let Some(ct) = color_target_id {
        if let Some(&cgid) = graph_images.get(&ct) {
            render_graph.mark_export(cgid, GraphAccessState::TransferSrc);
        }
    }

    let compiled_graph = render_graph.compile()?;

    Ok(Pm4DecodeOutput {
        command_list: cmd_list,
        schedule,
        render_graph,
        compiled_graph,
        packet_count,
        dwords_consumed: stream.len(),
        nop_count,
        sh_reg_writes,
        context_reg_writes,
        barriers_decoded,
        events_decoded,
        graphics_user_data,
        compute_user_data,
        active_blend_state,
        active_depth_state,
        indirect_draws,
        indirect_dispatches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd_translate::GuestPipelineKind;

    fn sample_resources() -> Pm4ResourceTable {
        let mut res = Pm4ResourceTable::new();
        res.register_buffer(
            GuestBufferId(1),
            GuestBufferDesc {
                size_bytes: 4096,
                element_count: 64,
                stride_bytes: 40,
                role: GuestBufferRole::Vertex,
                initial_state: GuestResourceState::VertexBuffer,
            },
        );
        res.register_buffer(
            GuestBufferId(2),
            GuestBufferDesc {
                size_bytes: 512,
                element_count: 64,
                stride_bytes: 2,
                role: GuestBufferRole::Index,
                initial_state: GuestResourceState::IndexBuffer,
            },
        );
        res.register_buffer(
            GuestBufferId(3),
            GuestBufferDesc {
                size_bytes: 256,
                element_count: 64,
                stride_bytes: 4,
                role: GuestBufferRole::ComputeInput,
                initial_state: GuestResourceState::StorageReadWrite,
            },
        );
        res.register_buffer(
            GuestBufferId(4),
            GuestBufferDesc {
                size_bytes: 256,
                element_count: 3,
                stride_bytes: 20,
                role: GuestBufferRole::IndirectArgs,
                initial_state: GuestResourceState::StorageReadWrite,
            },
        );
        res.register_image(
            GuestImageId(10),
            GuestImageDesc {
                width: 1280,
                height: 720,
                role: GuestImageRole::ColorTarget,
                initial_state: GuestResourceState::Undefined,
            },
        );
        res.register_image(
            GuestImageId(11),
            GuestImageDesc {
                width: 1280,
                height: 720,
                role: GuestImageRole::DepthTarget,
                initial_state: GuestResourceState::Undefined,
            },
        );
        res.register_image(
            GuestImageId(12),
            GuestImageDesc {
                width: 32,
                height: 32,
                role: GuestImageRole::Sampled2d,
                initial_state: GuestResourceState::ShaderRead,
            },
        );
        res.register_pipeline(
            GuestPipelineId(1),
            GuestPipelineDesc {
                kind: GuestPipelineKind::Compute,
            },
        );
        res.register_pipeline(
            GuestPipelineId(2),
            GuestPipelineDesc {
                kind: GuestPipelineKind::Graphics,
            },
        );
        res
    }

    #[test]
    fn round_trip_multipass_pm4_stream_decodes_to_guest_commands_and_render_graph() {
        let res = sample_resources();
        let mut enc = Pm4StreamEncoder::new();
        enc.nop(&[0xCAFE_BABE]).unwrap();

        // Write 64 user-data root dwords (256 B) into SH user-data slots.
        let user_data: Vec<u32> = (0..64u32).map(|i| 0xA000_0000 | i).collect();
        enc.set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_USER_DATA_BASE, &user_data)
            .unwrap();
        enc.set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_PIPELINE_ID, &[1])
            .unwrap();
        enc.set_sh_reg(
            PM4_SHADER_TYPE_COMPUTE,
            SH_REG_STORAGE_BASE,
            &[0, 3, 0, 0, 256, 0, 0],
        )
        .unwrap();
        enc.set_sh_reg(
            PM4_SHADER_TYPE_COMPUTE,
            SH_REG_STORAGE_BASE,
            &[1, 4, 0, 0, 256, 0, 1],
        )
        .unwrap();
        enc.dispatch_direct(1, 1, 1).unwrap();
        enc.event_write(Pm4EventKind::CsDone, 1).unwrap();

        // Transition indirect buffer + render targets.
        enc.acquire_mem_buffer(
            GuestBufferId(4),
            0,
            256,
            GuestResourceState::StorageReadWrite,
            GuestResourceState::IndirectBuffer,
        )
        .unwrap();
        enc.acquire_mem_image(
            GuestImageId(10),
            false,
            GuestResourceState::Undefined,
            GuestResourceState::ColorAttachment,
        )
        .unwrap();
        enc.acquire_mem_image(
            GuestImageId(11),
            true,
            GuestResourceState::Undefined,
            GuestResourceState::DepthAttachment,
        )
        .unwrap();

        enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_USER_DATA_BASE, &user_data)
            .unwrap();
        enc.set_context_reg(CTX_REG_COLOR_TARGET_ID, &[10]).unwrap();
        enc.set_context_reg(CTX_REG_DEPTH_TARGET_ID, &[11]).unwrap();
        enc.set_context_reg(CTX_REG_TARGET_WIDTH, &[1280, 720])
            .unwrap();
        enc.set_context_reg(
            CTX_REG_CLEAR_COLOR_R,
            &[
                0.06f32.to_bits(),
                0.08f32.to_bits(),
                0.14f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        enc.set_context_reg(CTX_REG_BLEND_STATE, &[0]).unwrap();
        enc.set_context_reg(CTX_REG_DEPTH_STATE, &[0b11]).unwrap();
        enc.set_context_reg(CTX_REG_PASS_CONTROL, &[1]).unwrap();

        enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, &[2])
            .unwrap();
        enc.set_viewport_scissor(0.0, 0.0, 1280.0, 720.0, 0.0, 1.0, 0, 0, 1280, 720)
            .unwrap();
        enc.set_sh_reg(
            PM4_SHADER_TYPE_GRAPHICS,
            SH_REG_VERTEX_BUFFER_BASE,
            &[1, 0, 0, 15, 40],
        )
        .unwrap();
        enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_TEXTURE_BASE, &[0, 12])
            .unwrap();
        enc.index_type(Pm4IndexType::U16).unwrap();
        enc.index_base(GuestBufferId(2), 0, 21).unwrap();
        enc.draw_index_2(12, 1, 0, 0, 0).unwrap();
        enc.draw_index_indirect_multi(GuestBufferId(4), 0, 3, 20)
            .unwrap();
        enc.set_context_reg(CTX_REG_PASS_CONTROL, &[0]).unwrap();
        enc.event_write(Pm4EventKind::PsDone, 2).unwrap();

        let decoded = decode_pm4_stream(enc.words(), &res).expect("valid multi-pass PM4 stream");
        assert_eq!(decoded.nop_count, 1);
        assert_eq!(decoded.barriers_decoded, 3);
        assert_eq!(decoded.events_decoded, 2);
        assert_eq!(decoded.compute_user_data, user_data);
        assert_eq!(decoded.graphics_user_data, user_data);
        assert_eq!(decoded.schedule.compute_dispatch_count, 1);
        assert_eq!(decoded.schedule.render_pass_count, 1);
        assert_eq!(decoded.schedule.draw_call_count, 4);
        assert_eq!(decoded.compiled_graph.passes.len(), 2);
        assert!(!decoded.compiled_graph.passes[1].pre_barriers.is_empty());
        assert_eq!(decoded.indirect_draws.len(), 1);
        assert_eq!(decoded.indirect_draws[0].draw_count, 3);
    }

    #[test]
    fn rejects_truncated_corrupt_and_out_of_bounds_pm4_streams() {
        let res = sample_resources();

        // 1. Empty stream
        assert!(decode_pm4_stream(&[], &res).is_err());

        // 2. Non-Type-3 header (Type 0 / Type 2)
        let bad_type = (2u32 << 30) | (PM4_IT_NOP as u32) << 8;
        assert!(decode_pm4_stream(&[bad_type, 0], &res).is_err());

        // 3. Truncated packet count (claims 10 payload words, only 2 follow)
        let trunc_hdr = encode_type3_header(10, Pm4Opcode::Nop, 0).unwrap();
        assert!(decode_pm4_stream(&[trunc_hdr, 1, 2], &res).is_err());

        // 4. Unknown opcode
        let bad_op = (3u32 << 30) | (0xFEu32 << 8);
        assert!(decode_pm4_stream(&[bad_op, 0], &res).is_err());

        // 5. Out-of-bounds buffer offset in INDEX_BASE & ACQUIRE_MEM & DRAW_INDEX_INDIRECT_MULTI
        let mut enc_oob = Pm4StreamEncoder::new();
        enc_oob.index_type(Pm4IndexType::U16).unwrap();
        enc_oob.index_base(GuestBufferId(2), 500, 20).unwrap();
        assert!(decode_pm4_stream(enc_oob.words(), &res).is_err());

        let mut enc_oob_acq = Pm4StreamEncoder::new();
        enc_oob_acq
            .acquire_mem_buffer(
                GuestBufferId(4),
                200,
                128,
                GuestResourceState::StorageReadWrite,
                GuestResourceState::IndirectBuffer,
            )
            .unwrap();
        assert!(decode_pm4_stream(enc_oob_acq.words(), &res).is_err());

        let mut enc_oob_ind = Pm4StreamEncoder::new();
        enc_oob_ind
            .draw_index_indirect_multi(GuestBufferId(4), 240, 2, 20)
            .unwrap();
        assert!(decode_pm4_stream(enc_oob_ind.words(), &res).is_err());

        // 6. Stride < 20 in DRAW_INDEX_INDIRECT
        let mut enc_bad_stride = Pm4StreamEncoder::new();
        enc_bad_stride
            .draw_index_indirect(GuestBufferId(4), 0, 12)
            .unwrap();
        assert!(decode_pm4_stream(enc_bad_stride.words(), &res).is_err());

        // 7. DISPATCH_INDIRECT round-trip + bounds check
        let mut enc_disp_ind = Pm4StreamEncoder::new();
        enc_disp_ind
            .set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_PIPELINE_ID, &[1])
            .unwrap();
        enc_disp_ind
            .acquire_mem_buffer(
                GuestBufferId(4),
                0,
                256,
                GuestResourceState::StorageReadWrite,
                GuestResourceState::IndirectBuffer,
            )
            .unwrap();
        enc_disp_ind.dispatch_indirect(GuestBufferId(4), 0).unwrap();
        let dec_ind =
            decode_pm4_stream(enc_disp_ind.words(), &res).expect("DISPATCH_INDIRECT valid");
        assert_eq!(dec_ind.indirect_dispatches.len(), 1);
        assert_eq!(dec_ind.indirect_dispatches[0].buffer, GuestBufferId(4));
        assert_eq!(dec_ind.schedule.compute_dispatch_count, 1);

        let mut enc_disp_oob = Pm4StreamEncoder::new();
        enc_disp_oob
            .dispatch_indirect(GuestBufferId(4), 252)
            .unwrap();
        assert!(decode_pm4_stream(enc_disp_oob.words(), &res).is_err());
    }
}
