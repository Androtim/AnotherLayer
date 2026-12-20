//! Live Vulkan GPU E2E tests for Entry #339 covering:
//! 1. `R10G10B10A2_UNORM` (DXGI 24 / `VK_FORMAT_A2B10G10R10_UNORM_PACK32`) HDR10 render target,
//!    4x MSAA -> 1x resolve, padded `CopyBufferToTexture` sub-box upload, `CopyTextureToTextureRegion`
//!    sub-box copy, out-of-bounds copy safety, and `R10G10B10A2_TYPELESS` (DXGI 23) sub-box clear.
//! 2. `R16G16B16A16_FLOAT` (DXGI 10 / `VK_FORMAT_R16G16B16A16_SFLOAT`) scRGB render target with
//!    super-white (> 1.0) and negative extended values, 4x MSAA -> 1x resolve, padded
//!    `CopyBufferToTexture` sub-box upload, `CopyTextureToTextureRegion` sub-box copy, and
//!    `R16G16B16A16_TYPELESS` (DXGI 9) sub-box clear.
//! 3. 3D `R16G16B16A16_FLOAT` texture out-of-bounds Z-slice copy safety (no silent clamp to last slice).
//! 4. Live display/HDR metadata probe & `SwapchainBridge` HDR10/scRGB negotiation sanity check.
//!
//! Runs on both RTX 4060 Ti and WSL Mesa Lavapipe; skips cleanly on headless CI without Vulkan.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::swapchain::{
    probe_display_capabilities, HdrMetadata, PresentMode, SwapchainBridge, SwapchainCapabilities,
    SwapchainColorFormat, SwapchainConfig, DEFAULT_HDR10_MAX_LUMINANCE_NITS,
};
use al_rhi::vulkan::VulkanDevice;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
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
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_VERTEX: u32 = 0;
const EXEC_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;

const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const DXGI_R16G16B16A16_TYPELESS: u32 = 9;
const DXGI_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_R10G10B10A2_TYPELESS: u32 = 23;
const DXGI_R10G10B10A2_UNORM: u32 = 24;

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

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn emit_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut w = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    w |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(w);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

fn build_diagonal_half_vs_spv() -> Vec<u32> {
    let verts = [
        [-1.0f32, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_arr3 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let t_ptr_fn_arr = b.id();
    let t_ptr_fn_vec4 = b.id();
    let c_3 = b.id();
    let v_vid = b.id();
    let v_pos = b.id();
    let v_arr = b.id();
    let c_verts = [b.id(), b.id(), b.id()];
    let c_arr = b.id();
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, fn_main],
        "main",
        &[v_vid, v_pos],
    );
    b.emit(OP_DECORATE, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_CONSTANT, &[t_u32, c_3, 3]);
    b.emit(OP_TYPE_ARRAY, &[t_arr3, t_vec4, c_3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_arr, SC_FUNCTION, t_arr3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_vec4, SC_FUNCTION, t_vec4]);

    let mut f_consts = Vec::new();
    for v in &verts {
        let mut comp = [0u32; 4];
        for (i, &val) in v.iter().enumerate() {
            let cid = b.id();
            b.emit(OP_CONSTANT, &[t_f32, cid, val.to_bits()]);
            comp[i] = cid;
        }
        f_consts.push(comp);
    }
    for (i, comp) in f_consts.iter().enumerate() {
        b.emit(
            OP_CONSTANT_COMPOSITE,
            &[t_vec4, c_verts[i], comp[0], comp[1], comp[2], comp[3]],
        );
    }
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_arr3, c_arr, c_verts[0], c_verts[1], c_verts[2]],
    );
    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vid, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_VARIABLE, &[t_ptr_fn_arr, v_arr, SC_FUNCTION]);
    b.emit(OP_STORE, &[v_arr, c_arr]);
    let idx = b.id();
    let p_elem = b.id();
    let pos_val = b.id();
    b.emit(OP_LOAD, &[t_i32, idx, v_vid]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_fn_vec4, p_elem, v_arr, idx]);
    b.emit(OP_LOAD, &[t_vec4, pos_val, p_elem]);
    b.emit(OP_STORE, &[v_pos, pos_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn build_solid_fs_spv(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_out = b.id();
    let v_out = b.id();
    let c_r = b.id();
    let c_g = b.id();
    let c_b = b.id();
    let c_a = b.id();
    let c_col = b.id();
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(OP_ENTRY_POINT, &[EXEC_FRAGMENT, fn_main], "main", &[v_out]);
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.emit(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out, SC_OUTPUT, t_vec4]);
    b.emit(OP_CONSTANT, &[t_f32, c_r, rgba[0].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_g, rgba[1].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_b, rgba[2].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_a, rgba[3].to_bits()]);
    b.emit(OP_CONSTANT_COMPOSITE, &[t_vec4, c_col, c_r, c_g, c_b, c_a]);
    b.emit(OP_VARIABLE, &[t_ptr_out, v_out, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_STORE, &[v_out, c_col]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn default_gfx_pso(
    id: u64,
    dxgi_format: u32,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    sample_count: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let default_stencil = D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    };
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil,
        back_stencil: default_stencil,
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
        rtv_formats: [dxgi_format; 8],
        dsv_format: 0,
    }
}

fn find_rb(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn pack_r10g10b10a2_unorm(rgba: [f32; 4]) -> u32 {
    let q10 = |v: f32| (v.clamp(0.0, 1.0) * 1023.0).round() as u32;
    let q2 = |v: f32| (v.clamp(0.0, 1.0) * 3.0).round() as u32;
    q10(rgba[0]) | (q10(rgba[1]) << 10) | (q10(rgba[2]) << 20) | (q2(rgba[3]) << 30)
}

fn unpack_r10g10b10a2_unorm(word: u32) -> [u32; 4] {
    [
        word & 0x3ff,
        (word >> 10) & 0x3ff,
        (word >> 20) & 0x3ff,
        (word >> 30) & 0x3,
    ]
}

fn read_u32(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> u32 {
    let off = y * row_pitch + x * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased < -14 {
        return sign;
    }
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    sign | (((unbiased + 15) as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = u32::from(mant);
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        let bits = sign | 0x7f80_0000 | (u32::from(mant) << 13);
        return f32::from_bits(bits);
    }
    let bits = sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13);
    f32::from_bits(bits)
}

fn pack_rgba16f(rgba: [f32; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for i in 0..4 {
        let b = f32_to_f16_bits(rgba[i]).to_le_bytes();
        out[i * 2] = b[0];
        out[i * 2 + 1] = b[1];
    }
    out
}

fn read_rgba16f(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [f32; 4] {
    let off = y * row_pitch + x * 8;
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let h = u16::from_le_bytes([bytes[off + i * 2], bytes[off + i * 2 + 1]]);
        out[i] = f16_bits_to_f32(h);
    }
    out
}

#[test]
fn entry339_r10g10b10a2_hdr10_rt_msaa_resolve_and_subbox_copy_e2e() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry339_hdr10] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 8;
    const H: u32 = 8;
    const PITCH: u32 = 256;

    const ID_MSAA: u64 = 339_101;
    const ID_RESOLVED: u64 = 339_102;
    const ID_SUBBOX_DST: u64 = 339_103;
    const ID_UPLOAD_BUF: u64 = 339_104;
    const ID_TYPELESS: u64 = 339_105;
    const ID_RB_RESOLVED: u64 = 339_106;
    const ID_RB_SUBBOX: u64 = 339_107;
    const ID_RB_TYPELESS: u64 = 339_108;
    const PSO_ID: u64 = 339_901;

    let bg = [0.10f32, 0.20, 0.30, 1.0];
    let fg = [0.80f32, 0.50, 0.20, 1.0];
    let patch_a = [0.95f32, 0.05, 0.60, 1.0];
    let patch_b = [0.02f32, 0.98, 0.40, 0.67];
    let typeless_fill = [0.75f32, 0.25, 0.50, 1.0];

    let mut upload_bytes = vec![0u8; (PITCH * 2) as usize];
    for row in 0..2usize {
        for col in 0..2usize {
            let w = if (row + col) % 2 == 0 {
                pack_r10g10b10a2_unorm(patch_a)
            } else {
                pack_r10g10b10a2_unorm(patch_b)
            };
            let off = row * (PITCH as usize) + col * 4;
            upload_bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_MSAA,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_R10G10B10A2_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RESOLVED,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R10G10B10A2_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_SUBBOX_DST,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R10G10B10A2_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TYPELESS,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R10G10B10A2_TYPELESS,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UPLOAD_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: upload_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_RESOLVED,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SUBBOX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_TYPELESS,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let gfx_pso = default_gfx_pso(
        PSO_ID,
        DXGI_R10G10B10A2_UNORM,
        build_diagonal_half_vs_spv(),
        build_solid_fs_spv(fg),
        4,
    );

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVED,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        // Clear destination and copy a 4x4 sub-box from top-left (fg) into [4, 4].
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_SUBBOX_DST,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_SUBBOX_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [4, 4, 0],
            src_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [4, 4, 1],
        },
        // Upload a 2x2 padded sub-box into [1, 2].
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SUBBOX_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 1,
            dst_y: 2,
            dst_z: 0,
            src_buf_id: ID_UPLOAD_BUF,
            src_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            depth: 1,
        },
        // Out-of-bounds sub-box copy must be safely skipped without corrupting pixels.
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_SUBBOX_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [W, H, 0],
            src_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [2, 2, 1],
        },
        // Typeless R10G10B10A2 sub-box clear must pack 10-10-10-2 bits accurately.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_TYPELESS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TYPELESS,
            mip_slice: 0,
            array_slice: 0,
            color_bits: [
                typeless_fill[0].to_bits(),
                typeless_fill[1].to_bits(),
                typeless_fill[2].to_bits(),
                typeless_fill[3].to_bits(),
            ],
            dst_box: Some([2, 3, 0, 3, 2, 1]),
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RESOLVED,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SUBBOX,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_SUBBOX_DST,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_TYPELESS,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_TYPELESS,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_UPLOAD_BUF, upload_bytes.as_slice())],
            &[
                (ID_RB_RESOLVED, (PITCH * H) as usize),
                (ID_RB_SUBBOX, (PITCH * H) as usize),
                (ID_RB_TYPELESS, (PITCH * H) as usize),
            ],
            &[gfx_pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry339 R10G10B10A2 batch");

    let resolved = find_rb(&rb.readback_buffers, ID_RB_RESOLVED);
    let subbox = find_rb(&rb.readback_buffers, ID_RB_SUBBOX);
    let typeless = find_rb(&rb.readback_buffers, ID_RB_TYPELESS);

    let bg_q = unpack_r10g10b10a2_unorm(pack_r10g10b10a2_unorm(bg));
    let fg_q = unpack_r10g10b10a2_unorm(pack_r10g10b10a2_unorm(fg));

    // D3D12 Y-up flipped viewport: covered interior is (0, H - 1), uncovered background is (W - 1, 0).
    let p_fg = unpack_r10g10b10a2_unorm(read_u32(resolved, PITCH as usize, 0, (H - 1) as usize));
    let p_bg = unpack_r10g10b10a2_unorm(read_u32(resolved, PITCH as usize, (W - 1) as usize, 0));
    for c in 0..3 {
        assert!(
            p_fg[c].abs_diff(fg_q[c]) <= 2,
            "R10G10B10A2 fg mismatch on {dev_name} ch {c}: got {} want {}",
            p_fg[c],
            fg_q[c]
        );
        assert!(
            p_bg[c].abs_diff(bg_q[c]) <= 2,
            "R10G10B10A2 bg mismatch on {dev_name} ch {c}: got {} want {}",
            p_bg[c],
            bg_q[c]
        );
    }
    assert_eq!(p_fg[3], 3);
    assert_eq!(p_bg[3], 3);

    // Along the diagonal hypotenuse, 4x MSAA must produce anti-aliased edge pixels.
    let mut aa_count = 0usize;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let p = unpack_r10g10b10a2_unorm(read_u32(resolved, PITCH as usize, x, y));
            if p[0] > bg_q[0] + 4 && p[0] + 4 < fg_q[0] {
                aa_count += 1;
            }
        }
    }
    assert!(
        aa_count > 0,
        "expected MSAA edge blend pixels on {dev_name}, got 0"
    );

    // Sub-box upload at [1, 2]..[3, 4] must match exact packed bits.
    for row in 0..2usize {
        for col in 0..2usize {
            let want = if (row + col) % 2 == 0 {
                pack_r10g10b10a2_unorm(patch_a)
            } else {
                pack_r10g10b10a2_unorm(patch_b)
            };
            let got = read_u32(subbox, PITCH as usize, 1 + col, 2 + row);
            assert_eq!(
                got,
                want,
                "R10G10B10A2 sub-box upload mismatch on {dev_name} at ({},{})",
                1 + col,
                2 + row
            );
        }
    }

    // Sub-box copy from resolved [0,0] into dst [4,4] must match exact word.
    assert_eq!(
        read_u32(subbox, PITCH as usize, 4, 4),
        read_u32(resolved, PITCH as usize, 0, 0),
        "R10G10B10A2 CopyTextureToTextureRegion mismatch on {dev_name}"
    );
    // Sub-box copy of interior fg pixel (0, 3) into dst (4, 7) must also match exact word.
    assert_eq!(
        read_u32(subbox, PITCH as usize, 4, 7),
        read_u32(resolved, PITCH as usize, 0, 3),
        "R10G10B10A2 CopyTextureToTextureRegion interior mismatch on {dev_name}"
    );
    // Untouched sentinel pixel at (0, 0) remains black with alpha=1.
    assert_eq!(
        read_u32(subbox, PITCH as usize, 0, 0),
        pack_r10g10b10a2_unorm([0.0, 0.0, 0.0, 1.0])
    );

    // Typeless R10G10B10A2 sub-box clear verification.
    let want_typeless = pack_r10g10b10a2_unorm(typeless_fill);
    assert_eq!(
        read_u32(typeless, PITCH as usize, 2, 3),
        want_typeless,
        "R10G10B10A2_TYPELESS sub-box clear inside mismatch on {dev_name}"
    );
    assert_eq!(
        read_u32(typeless, PITCH as usize, 4, 4),
        want_typeless,
        "R10G10B10A2_TYPELESS sub-box clear corner mismatch on {dev_name}"
    );
    assert_eq!(
        read_u32(typeless, PITCH as usize, 0, 0),
        pack_r10g10b10a2_unorm([0.0, 0.0, 0.0, 1.0]),
        "R10G10B10A2_TYPELESS sub-box clear leaked outside on {dev_name}"
    );
    eprintln!("[entry339_hdr10] PASS on {dev_name}");
}

#[test]
fn entry339_r16g16b16a16_scrgb_rt_msaa_resolve_subbox_and_3d_oob_e2e() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry339_scrgb] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 8;
    const H: u32 = 8;
    const PITCH: u32 = 256;

    const ID_MSAA: u64 = 339_201;
    const ID_RESOLVED: u64 = 339_202;
    const ID_SUBBOX_DST: u64 = 339_203;
    const ID_TYPELESS: u64 = 339_204;
    const ID_TEX3D: u64 = 339_205;
    const ID_UPLOAD_BUF: u64 = 339_206;
    const ID_UPLOAD_3D: u64 = 339_207;
    const ID_RB_RESOLVED: u64 = 339_208;
    const ID_RB_SUBBOX: u64 = 339_209;
    const ID_RB_TYPELESS: u64 = 339_210;
    const ID_RB_3D_Z0: u64 = 339_211;
    const ID_RB_3D_Z1: u64 = 339_212;
    const PSO_ID: u64 = 339_902;

    // Extended scRGB values: negative channel on background, super-white (> 1.0) on foreground.
    let bg = [0.25f32, -0.50, 0.50, 1.0];
    let fg = [2.50f32, 4.00, 1.25, 1.0];
    let patch_a = [1.50f32, -0.25, 8.00, 1.0];
    let patch_b = [-1.25f32, 3.25, 0.125, 0.5];
    let typeless_fill = [6.00f32, -0.75, 2.25, 1.0];
    let z0_color = [1.0f32, 2.0, 3.0, 1.0];
    let z1_color = [4.0f32, 5.0, 6.0, 1.0];

    let mut upload_bytes = vec![0u8; (PITCH * 2) as usize];
    for row in 0..2usize {
        for col in 0..2usize {
            let px = if (row + col) % 2 == 0 {
                pack_rgba16f(patch_a)
            } else {
                pack_rgba16f(patch_b)
            };
            let off = row * (PITCH as usize) + col * 8;
            upload_bytes[off..off + 8].copy_from_slice(&px);
        }
    }

    let mut upload_3d = vec![0u8; (PITCH * 2 * 2) as usize];
    let px0 = pack_rgba16f(z0_color);
    let px1 = pack_rgba16f(z1_color);
    for z in 0..2usize {
        let px = if z == 0 { px0 } else { px1 };
        for row in 0..2usize {
            for col in 0..2usize {
                let off = z * ((PITCH * 2) as usize) + row * (PITCH as usize) + col * 8;
                upload_3d[off..off + 8].copy_from_slice(&px);
            }
        }
    }

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_MSAA,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RESOLVED,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_SUBBOX_DST,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TYPELESS,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_R16G16B16A16_TYPELESS,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX3D,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4,
                width: 2,
                height: 2,
                depth_or_array_size: 2,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UPLOAD_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: upload_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UPLOAD_3D,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: upload_3d.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_RESOLVED,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SUBBOX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_TYPELESS,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_3D_Z0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * 2),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_3D_Z1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * 2),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let gfx_pso = default_gfx_pso(
        PSO_ID,
        DXGI_R16G16B16A16_FLOAT,
        build_diagonal_half_vs_spv(),
        build_solid_fs_spv(fg),
        4,
    );

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVED,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_SUBBOX_DST,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_SUBBOX_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [4, 4, 0],
            src_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [4, 4, 1],
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SUBBOX_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 1,
            dst_y: 2,
            dst_z: 0,
            src_buf_id: ID_UPLOAD_BUF,
            src_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            depth: 1,
        },
        // Typeless R16G16B16A16 sub-box clear verification.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_TYPELESS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TYPELESS,
            mip_slice: 0,
            array_slice: 0,
            color_bits: [
                typeless_fill[0].to_bits(),
                typeless_fill[1].to_bits(),
                typeless_fill[2].to_bits(),
                typeless_fill[3].to_bits(),
            ],
            dst_box: Some([2, 3, 0, 3, 2, 1]),
        },
        // Initialize 3D texture slices z=0 and z=1.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX3D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UPLOAD_3D,
            src_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            depth: 2,
        },
        // Out-of-bounds dst_z=2 must be skipped cleanly instead of overwriting z=1.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX3D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 2,
            src_buf_id: ID_UPLOAD_BUF,
            src_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_TEX3D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 2],
            src_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [2, 2, 1],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RESOLVED,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SUBBOX,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_SUBBOX_DST,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_TYPELESS,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_TYPELESS,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_3D_Z0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            src_tex_id: ID_TEX3D,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_3D_Z1,
            dst_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            src_tex_id: ID_TEX3D,
            src_mip: 0,
            src_array_slice: 1,
        },
    ];

    let rb = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (ID_UPLOAD_BUF, upload_bytes.as_slice()),
                (ID_UPLOAD_3D, upload_3d.as_slice()),
            ],
            &[
                (ID_RB_RESOLVED, (PITCH * H) as usize),
                (ID_RB_SUBBOX, (PITCH * H) as usize),
                (ID_RB_TYPELESS, (PITCH * H) as usize),
                (ID_RB_3D_Z0, (PITCH * 2) as usize),
                (ID_RB_3D_Z1, (PITCH * 2) as usize),
            ],
            &[gfx_pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry339 R16G16B16A16_FLOAT batch");

    let resolved = find_rb(&rb.readback_buffers, ID_RB_RESOLVED);
    let subbox = find_rb(&rb.readback_buffers, ID_RB_SUBBOX);
    let typeless = find_rb(&rb.readback_buffers, ID_RB_TYPELESS);
    let z0 = find_rb(&rb.readback_buffers, ID_RB_3D_Z0);
    let z1 = find_rb(&rb.readback_buffers, ID_RB_3D_Z1);

    let p_fg = read_rgba16f(resolved, PITCH as usize, 0, (H - 1) as usize);
    let p_bg = read_rgba16f(resolved, PITCH as usize, (W - 1) as usize, 0);
    for c in 0..4 {
        assert!(
            (p_fg[c] - fg[c]).abs() <= 0.01,
            "scRGB fg mismatch on {dev_name} ch {c}: got {} want {}",
            p_fg[c],
            fg[c]
        );
        assert!(
            (p_bg[c] - bg[c]).abs() <= 0.01,
            "scRGB bg mismatch on {dev_name} ch {c}: got {} want {}",
            p_bg[c],
            bg[c]
        );
    }
    let mut aa_count = 0usize;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let p = read_rgba16f(resolved, PITCH as usize, x, y);
            if p[0] > bg[0] + 0.05 && p[0] + 0.05 < fg[0] {
                aa_count += 1;
            }
        }
    }
    assert!(
        aa_count > 0,
        "expected scRGB MSAA edge blend pixels on {dev_name}, got 0"
    );

    // Exact fp16 sub-box upload round-trip.
    for row in 0..2usize {
        for col in 0..2usize {
            let want = if (row + col) % 2 == 0 {
                patch_a
            } else {
                patch_b
            };
            let got = read_rgba16f(subbox, PITCH as usize, 1 + col, 2 + row);
            assert_eq!(
                got,
                want,
                "scRGB sub-box upload mismatch on {dev_name} at ({},{})",
                1 + col,
                2 + row
            );
        }
    }

    // Exact sub-box copy from resolved [0,0] into dst [4,4].
    assert_eq!(
        read_rgba16f(subbox, PITCH as usize, 4, 4),
        read_rgba16f(resolved, PITCH as usize, 0, 0),
        "scRGB CopyTextureToTextureRegion mismatch on {dev_name}"
    );
    assert_eq!(
        read_rgba16f(subbox, PITCH as usize, 4, 7),
        read_rgba16f(resolved, PITCH as usize, 0, 3),
        "scRGB CopyTextureToTextureRegion interior mismatch on {dev_name}"
    );
    assert_eq!(
        read_rgba16f(subbox, PITCH as usize, 0, 0),
        [0.0, 0.0, 0.0, 1.0]
    );

    // Typeless R16G16B16A16 sub-box clear verification (also guards against the
    // NVIDIA 621.24 ClearRtv + sub-box ClearTextureRegion + unrelated UNDEFINED upload hazard).
    assert_eq!(
        read_rgba16f(typeless, PITCH as usize, 2, 3),
        typeless_fill,
        "R16G16B16A16_TYPELESS sub-box clear inside mismatch on {dev_name}"
    );
    assert_eq!(
        read_rgba16f(typeless, PITCH as usize, 4, 4),
        typeless_fill,
        "R16G16B16A16_TYPELESS sub-box clear corner mismatch on {dev_name}"
    );
    assert_eq!(
        read_rgba16f(typeless, PITCH as usize, 0, 0),
        [0.0, 0.0, 0.0, 1.0],
        "R16G16B16A16_TYPELESS sub-box clear leaked outside on {dev_name}"
    );

    // 3D out-of-bounds dst_z=2 copies must not overwrite z=1 or z=0.
    assert_eq!(read_rgba16f(z0, PITCH as usize, 0, 0), z0_color);
    assert_eq!(read_rgba16f(z1, PITCH as usize, 0, 0), z1_color);

    // Probe live HDR capabilities and confirm SwapchainBridge metadata sanitization never fails.
    let probe = probe_display_capabilities(Some(exec.vulkan_device()));
    let hdr_caps = SwapchainCapabilities {
        supported_formats: vec![
            SwapchainColorFormat::SdrSrgb,
            SwapchainColorFormat::Hdr10St2084,
            SwapchainColorFormat::ScRgbLinearFp16,
        ],
        supported_present_modes: vec![PresentMode::Fifo],
        dxgi_allow_tearing: probe.capabilities.dxgi_allow_tearing,
        vk_khr_surface: true,
        vk_khr_swapchain: true,
        vk_ext_swapchain_colorspace: true,
        vk_ext_hdr_metadata: probe.vk_ext_hdr_metadata,
    };
    let sc = SwapchainBridge::new(
        SwapchainConfig {
            width: 1920,
            height: 1080,
            image_count: 3,
            preferred_format: SwapchainColorFormat::ScRgbLinearFp16,
            preferred_present_mode: PresentMode::Fifo,
            hdr_max_luminance_nits: f32::INFINITY,
        },
        hdr_caps,
        None,
    )
    .expect("swapchain init");
    assert_eq!(sc.active_format(), SwapchainColorFormat::ScRgbLinearFp16);
    assert_eq!(
        sc.hdr_max_luminance_nits(),
        DEFAULT_HDR10_MAX_LUMINANCE_NITS
    );
    assert!(
        HdrMetadata::hdr10_bt2020_default(sc.hdr_max_luminance_nits())
            .validate()
            .is_ok()
    );

    eprintln!(
        "[entry339_scrgb] PASS on {dev_name} (vk_ext_hdr_metadata={}, colorspace={})",
        probe.vk_ext_hdr_metadata, probe.vk_ext_swapchain_colorspace
    );
}
