//! Live Mesa Lavapipe E2E verification for Entry #301:
//! 1. Multi-viewport and multi-scissor rendering (`multiViewport` + dynamic viewport/scissor
//!    arrays with Geometry Shader `SV_ViewportArrayIndex` routing into 2 viewports simultaneously)
//! 2. Independent Multi-Render-Target (MRT) blend states (`independentBlend` across 4 color
//!    targets RT0..RT3 with distinct blend enable, factors, ops, and color write masks)
//! 3. SRV mip subresource range (`most_detailed_mip`, `mip_levels`) and sampler LOD clamps
//!    (`min_lod`, `max_lod`, `mip_lod_bias`, `samplerAnisotropy` + limit/NaN sanitization)
//!
//! Every live Vulkan test skips gracefully when no Vulkan ICD is available or when the active
//! adapter does not advertise the required physical device feature.

use al_rhi::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, VulkanDevice,
};

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;

const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_MULTI_VIEWPORT: u32 = 57;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_FRAGMENT: u32 = 4;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_TRIANGLES: u32 = 21;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 28;
const EXEC_MODE_INVOCATIONS: u32 = 29;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;

const DIM_2D: u32 = 1;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_5, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(word);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Vertex shader: reads `vec4 pos` at location 0 and writes `gl_Position`.
fn build_vs_pos() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let in_pos = b.id();
    let out_pos = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let loaded = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_VERTEX, main_fn],
        "main",
        &[in_pos, out_pos],
    );
    b.op(71, &[in_pos, DEC_LOCATION, 0]);
    b.op(71, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_in_v4f, in_pos, SC_INPUT]);
    b.op(59, &[ptr_out_v4f, out_pos, SC_OUTPUT]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(61, &[v4f_ty, loaded, in_pos]);
    b.op(62, &[out_pos, loaded]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Geometry shader: emits two fullscreen triangles targeting `ViewportIndex` 0 (red) and 1 (green).
fn build_gs_two_viewports() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let i32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_out_v4f = b.id();
    let ptr_out_i32 = b.id();
    let out_pos = b.id();
    let out_vp_idx = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();

    let c_neg1 = b.id();
    let c_0 = b.id();
    let c_1 = b.id();
    let c_3 = b.id();
    let c_i0 = b.id();
    let c_i1 = b.id();
    let p0 = b.id();
    let p1 = b.id();
    let p2 = b.id();
    let red = b.id();
    let green = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(17, &[CAP_GEOMETRY]);
    b.op(17, &[CAP_MULTI_VIEWPORT]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_GEOMETRY, main_fn],
        "main",
        &[out_pos, out_vp_idx, out_col],
    );
    b.op(16, &[main_fn, EXEC_MODE_TRIANGLES]);
    b.op(16, &[main_fn, EXEC_MODE_INVOCATIONS, 1]);
    b.op(16, &[main_fn, EXEC_MODE_OUTPUT_TRIANGLE_STRIP]);
    b.op(16, &[main_fn, EXEC_MODE_OUTPUT_VERTICES, 6]);

    b.op(71, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(71, &[out_vp_idx, DEC_BUILTIN, BUILTIN_VIEWPORT_INDEX]);
    b.op(71, &[out_col, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(21, &[i32_ty, 32, 1]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(32, &[ptr_out_i32, SC_OUTPUT, i32_ty]);
    b.op(59, &[ptr_out_v4f, out_pos, SC_OUTPUT]);
    b.op(59, &[ptr_out_i32, out_vp_idx, SC_OUTPUT]);
    b.op(59, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(43, &[f32_ty, c_neg1, (-1.0f32).to_bits()]);
    b.op(43, &[f32_ty, c_0, 0.0f32.to_bits()]);
    b.op(43, &[f32_ty, c_1, 1.0f32.to_bits()]);
    b.op(43, &[f32_ty, c_3, 3.0f32.to_bits()]);
    b.op(43, &[i32_ty, c_i0, 0]);
    b.op(43, &[i32_ty, c_i1, 1]);
    b.op(44, &[v4f_ty, p0, c_neg1, c_neg1, c_0, c_1]);
    b.op(44, &[v4f_ty, p1, c_3, c_neg1, c_0, c_1]);
    b.op(44, &[v4f_ty, p2, c_neg1, c_3, c_0, c_1]);
    b.op(44, &[v4f_ty, red, c_1, c_0, c_0, c_1]);
    b.op(44, &[v4f_ty, green, c_0, c_1, c_0, c_1]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);

    // Emit triangle targeting viewport 0 (red).
    for pos_id in [p0, p1, p2] {
        b.op(62, &[out_pos, pos_id]);
        b.op(62, &[out_vp_idx, c_i0]);
        b.op(62, &[out_col, red]);
        b.op(218, &[]); // OpEmitVertex
    }
    b.op(219, &[]); // OpEndPrimitive

    // Emit triangle targeting viewport 1 (green).
    for pos_id in [p0, p1, p2] {
        b.op(62, &[out_pos, pos_id]);
        b.op(62, &[out_vp_idx, c_i1]);
        b.op(62, &[out_col, green]);
        b.op(218, &[]); // OpEmitVertex
    }
    b.op(219, &[]); // OpEndPrimitive

    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Fragment shader: forwards `vec4` input at location 0 to color output location 0.
fn build_fs_passthrough_loc0() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let in_col = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let loaded = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_FRAGMENT, main_fn],
        "main",
        &[in_col, out_col],
    );
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[in_col, DEC_LOCATION, 0]);
    b.op(71, &[out_col, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_in_v4f, in_col, SC_INPUT]);
    b.op(59, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(61, &[v4f_ty, loaded, in_col]);
    b.op(62, &[out_col, loaded]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Fragment shader writing 4 distinct constant `vec4` outputs to RT0..RT3.
fn build_fs_mrt4(colors: [[f32; 4]; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_out_v4f = b.id();
    let outs = [b.id(), b.id(), b.id(), b.id()];
    let main_fn = b.id();
    let entry_lbl = b.id();

    let mut vec_ids = [0u32; 4];
    let mut comp_ids = [[0u32; 4]; 4];
    for (i, c) in comp_ids.iter_mut().enumerate() {
        for slot in c.iter_mut() {
            *slot = b.id();
        }
        vec_ids[i] = b.id();
    }

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &outs);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    for (i, &out_id) in outs.iter().enumerate() {
        b.op(71, &[out_id, DEC_LOCATION, i as u32]);
    }

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    for &out_id in &outs {
        b.op(59, &[ptr_out_v4f, out_id, SC_OUTPUT]);
    }
    for i in 0..4 {
        for j in 0..4 {
            b.op(43, &[f32_ty, comp_ids[i][j], colors[i][j].to_bits()]);
        }
        b.op(
            44,
            &[
                v4f_ty,
                vec_ids[i],
                comp_ids[i][0],
                comp_ids[i][1],
                comp_ids[i][2],
                comp_ids[i][3],
            ],
        );
    }

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    for i in 0..4 {
        b.op(62, &[outs[i], vec_ids[i]]);
    }
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Vertex shader reading `vec4 pos` (loc 0) and `vec2 uv` (loc 1).
fn build_vs_pos_uv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v2f_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_in_v2f = b.id();
    let ptr_out_v4f = b.id();
    let ptr_out_v2f = b.id();
    let in_pos = b.id();
    let in_uv = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let ld_pos = b.id();
    let ld_uv = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_VERTEX, main_fn],
        "main",
        &[in_pos, in_uv, out_pos, out_uv],
    );
    b.op(71, &[in_pos, DEC_LOCATION, 0]);
    b.op(71, &[in_uv, DEC_LOCATION, 1]);
    b.op(71, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(71, &[out_uv, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v2f_ty, f32_ty, 2]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(32, &[ptr_in_v2f, SC_INPUT, v2f_ty]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(32, &[ptr_out_v2f, SC_OUTPUT, v2f_ty]);
    b.op(59, &[ptr_in_v4f, in_pos, SC_INPUT]);
    b.op(59, &[ptr_in_v2f, in_uv, SC_INPUT]);
    b.op(59, &[ptr_out_v4f, out_pos, SC_OUTPUT]);
    b.op(59, &[ptr_out_v2f, out_uv, SC_OUTPUT]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(61, &[v4f_ty, ld_pos, in_pos]);
    b.op(61, &[v2f_ty, ld_uv, in_uv]);
    b.op(62, &[out_pos, ld_pos]);
    b.op(62, &[out_uv, ld_uv]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Fragment shader sampling `texture2D` at set 0 binding 0 with `sampler` at set 0 binding 1
/// using implicit derivatives (`OpImageSampleImplicitLod`) so sampler `min_lod`, `max_lod`,
/// `mip_lod_bias`, and SRV `most_detailed_mip` / `mip_levels` directly govern the sampled mip.
fn build_fs_sample_tex_2d() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v2f_ty = b.id();
    let v4f_ty = b.id();
    let img_ty = b.id();
    let samp_ty = b.id();
    let sampled_img_ty = b.id();
    let ptr_uc_img = b.id();
    let ptr_uc_samp = b.id();
    let ptr_in_v2f = b.id();
    let ptr_out_v4f = b.id();
    let var_img = b.id();
    let var_samp = b.id();
    let in_uv = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let ld_img = b.id();
    let ld_samp = b.id();
    let combined = b.id();
    let ld_uv = b.id();
    let sampled = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_FRAGMENT, main_fn],
        "main",
        &[var_img, var_samp, in_uv, out_col],
    );
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);

    b.op(71, &[var_img, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[var_img, DEC_BINDING, 0]);
    b.op(71, &[var_samp, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[var_samp, DEC_BINDING, 1]);
    b.op(71, &[in_uv, DEC_LOCATION, 0]);
    b.op(71, &[out_col, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v2f_ty, f32_ty, 2]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(25, &[img_ty, f32_ty, DIM_2D, 0, 0, 0, 1, 0]); // OpTypeImage
    b.op(26, &[samp_ty]); // OpTypeSampler
    b.op(27, &[sampled_img_ty, img_ty]); // OpTypeSampledImage
    b.op(32, &[ptr_uc_img, SC_UNIFORM_CONSTANT, img_ty]);
    b.op(32, &[ptr_uc_samp, SC_UNIFORM_CONSTANT, samp_ty]);
    b.op(32, &[ptr_in_v2f, SC_INPUT, v2f_ty]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);

    b.op(59, &[ptr_uc_img, var_img, SC_UNIFORM_CONSTANT]);
    b.op(59, &[ptr_uc_samp, var_samp, SC_UNIFORM_CONSTANT]);
    b.op(59, &[ptr_in_v2f, in_uv, SC_INPUT]);
    b.op(59, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(61, &[img_ty, ld_img, var_img]);
    b.op(61, &[samp_ty, ld_samp, var_samp]);
    b.op(86, &[sampled_img_ty, combined, ld_img, ld_samp]); // OpSampledImage
    b.op(61, &[v2f_ty, ld_uv, in_uv]);
    b.op(87, &[v4f_ty, sampled, combined, ld_uv]); // OpImageSampleImplicitLod
    b.op(62, &[out_col, sampled]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

fn default_stencil_op() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    }
}

fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn fullscreen_tri_pos_bytes() -> Vec<u8> {
    f32_slice_to_bytes(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ])
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .expect("missing readback buffer")
}

fn read_px(buf: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn assert_rgba_close(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn solid_rgba_rows(width: u32, height: u32, pitch: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let off = y * pitch as usize + x * 4;
            out[off..off + 4].copy_from_slice(&rgba);
        }
    }
    out
}

#[test]
fn multi_viewport_multi_scissor_gs_renders_distinct_colors_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry301_multi_vp] SKIP: no Vulkan ICD available");
        return;
    };
    if !dev.supports_multi_viewport() || !dev.supports_geometry_shader() || dev.max_viewports() < 2
    {
        eprintln!(
            "[entry301_multi_vp] SKIP: multiViewport={}, geometryShader={}, maxViewports={} on {}",
            dev.supports_multi_viewport(),
            dev.supports_geometry_shader(),
            dev.max_viewports(),
            dev.adapter_info().device_name
        );
        return;
    }
    let dev_name = dev.adapter_info().device_name.clone();
    let max_vps = dev.max_viewports();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 16;
    const H: u32 = 8;
    const PITCH: u32 = 256;
    const ID_VB: u64 = 1;
    const ID_RT_FULL: u64 = 2;
    const ID_RT_CLIP: u64 = 3;
    const ID_RB_FULL: u64 = 4;
    const ID_RB_CLIP: u64 = 5;
    const PSO_GS_MVP: u64 = 100;

    let vb_bytes = fullscreen_tri_pos_bytes();
    let resources = vec![
        D3d12ExecResourceSpec {
            id: ID_VB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RT_FULL,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RT_CLIP,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_FULL,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_CLIP,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_GS_MVP,
        vs_spirv: build_vs_pos(),
        gs_spirv: Some(build_gs_two_viewports()),
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_fs_passthrough_loc0()),
        bindings: Vec::new(),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: 2, // R32G32B32A32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        num_rts: 1,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
        sample_count: 1,
        cull_mode: 1, // NONE
        front_ccw: false,
        fill_mode: 3, // SOLID
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_clamp_enable: false,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_op(),
        back_stencil: default_stencil_op(),
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
    };

    let cmds = vec![
        // Pass 1: 2 viewports side-by-side + 1 full-area scissor (tests count-matching too).
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_FULL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_FULL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![
            [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            [8.0, 0.0, 8.0, 8.0, 0.0, 1.0],
        ]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GS_MVP,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: ID_RT_FULL,
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: ID_RB_FULL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
        },
        // Pass 2: 2 viewports side-by-side + 2 distinct scissors clipping opposite halves.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_CLIP,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_CLIP, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![
            [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            [8.0, 0.0, 8.0, 8.0, 0.0, 1.0],
        ]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 4], [8, 4, 16, 8]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GS_MVP,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: ID_RT_CLIP,
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: ID_RB_CLIP,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
        },
    ];

    let rb_bytes = (PITCH * H) as usize;
    let res = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_RB_FULL, rb_bytes), (ID_RB_CLIP, rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute multi-viewport batch");

    let full = find_rb(&res.readback_buffers, ID_RB_FULL);
    let clip = find_rb(&res.readback_buffers, ID_RB_CLIP);

    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let clear_blue = [0, 0, 255, 255];

    // Pass 1: left half red (VP0), right half green (VP1).
    assert_eq!(read_px(full, PITCH as usize, 2, 2), red, "full VP0 (2,2)");
    assert_eq!(read_px(full, PITCH as usize, 6, 6), red, "full VP0 (6,6)");
    assert_eq!(
        read_px(full, PITCH as usize, 10, 2),
        green,
        "full VP1 (10,2)"
    );
    assert_eq!(
        read_px(full, PITCH as usize, 14, 6),
        green,
        "full VP1 (14,6)"
    );

    // Pass 2: multi-scissor clips VP0 to top half and VP1 to bottom half.
    assert_eq!(
        read_px(clip, PITCH as usize, 2, 2),
        red,
        "clip VP0 top-left"
    );
    assert_eq!(
        read_px(clip, PITCH as usize, 2, 6),
        clear_blue,
        "clip VP0 bottom-left masked by SC0"
    );
    assert_eq!(
        read_px(clip, PITCH as usize, 12, 2),
        clear_blue,
        "clip VP1 top-right masked by SC1"
    );
    assert_eq!(
        read_px(clip, PITCH as usize, 12, 6),
        green,
        "clip VP1 bottom-right"
    );

    eprintln!(
        "[entry301_multi_vp] PASS on {dev_name}: maxViewports={max_vps}, GS ViewportIndex=0/1 and 2 independent scissors verified"
    );
}

#[test]
fn mrt_independent_blend_and_write_masks_4_targets_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry301_mrt_blend] SKIP: no Vulkan ICD available");
        return;
    };
    if !dev.supports_independent_blend() {
        eprintln!(
            "[entry301_mrt_blend] SKIP: independentBlend unavailable on {}",
            dev.adapter_info().device_name
        );
        return;
    }
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 4;
    const H: u32 = 4;
    const PITCH: u32 = 256;
    const ID_VB: u64 = 1;
    const RT_IDS: [u64; 4] = [10, 11, 12, 13];
    const RB_IDS: [u64; 4] = [20, 21, 22, 23];
    const PSO_MRT4: u64 = 200;

    let vb_bytes = fullscreen_tri_pos_bytes();
    let mut resources = vec![D3d12ExecResourceSpec {
        id: ID_VB,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: vb_bytes.len() as u64,
            is_upload: true,
            is_readback: false,
        },
        placed_heap: None,
    }];
    for &id in &RT_IDS {
        resources.push(D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        });
    }
    for &id in &RB_IDS {
        resources.push(D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
    }

    let src_colors = [
        [0.2, 0.4, 0.6, 0.8],   // RT0: opaque replace
        [1.0, 0.0, 0.0, 0.5],   // RT1: alpha blend
        [0.25, 0.25, 0.5, 0.5], // RT2: additive, R+B mask (0x5)
        [0.8, 0.6, 0.4, 1.0],   // RT3: rev-sub with BLEND_FACTOR, R+G+B mask (0x7)
    ];

    let mut blend_enable = [false; 8];
    let mut src_blend = [2u32; 8];
    let mut dst_blend = [1u32; 8];
    let mut blend_op = [1u32; 8];
    let mut src_blend_alpha = [2u32; 8];
    let mut dst_blend_alpha = [1u32; 8];
    let mut blend_op_alpha = [1u32; 8];
    let mut write_mask = [0xFu8; 8];

    // RT0: blend OFF, full write mask.
    blend_enable[0] = false;
    write_mask[0] = 0xF;

    // RT1: standard alpha blend (SRC_ALPHA / INV_SRC_ALPHA / ADD).
    blend_enable[1] = true;
    src_blend[1] = 5; // SRC_ALPHA
    dst_blend[1] = 6; // INV_SRC_ALPHA
    blend_op[1] = 1; // ADD
    src_blend_alpha[1] = 2; // ONE
    dst_blend_alpha[1] = 1; // ZERO
    blend_op_alpha[1] = 1;
    write_mask[1] = 0xF;

    // RT2: additive blend (ONE / ONE / ADD), R+B write mask only.
    blend_enable[2] = true;
    src_blend[2] = 2; // ONE
    dst_blend[2] = 2; // ONE
    blend_op[2] = 1; // ADD
    src_blend_alpha[2] = 2;
    dst_blend_alpha[2] = 2;
    blend_op_alpha[2] = 1;
    write_mask[2] = 0x5;

    // RT3: reverse subtract with constant blend factor (BLEND_FACTOR / ONE / REV_SUBTRACT), RGB mask.
    blend_enable[3] = true;
    src_blend[3] = 14; // BLEND_FACTOR
    dst_blend[3] = 2; // ONE
    blend_op[3] = 3; // REV_SUBTRACT
    src_blend_alpha[3] = 2;
    dst_blend_alpha[3] = 2;
    blend_op_alpha[3] = 1;
    write_mask[3] = 0x7;

    let pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_MRT4,
        vs_spirv: build_vs_pos(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_fs_mrt4(src_colors)),
        bindings: Vec::new(),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        num_rts: 4,
        rtv_formats: [28, 28, 28, 28, 0, 0, 0, 0],
        dsv_format: 0,
        sample_count: 1,
        cull_mode: 1,
        front_ccw: false,
        fill_mode: 3,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_clamp_enable: false,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_op(),
        back_stencil: default_stencil_op(),
        alpha_to_coverage_enable: false,
        blend_enable,
        src_blend,
        dst_blend,
        blend_op,
        src_blend_alpha,
        dst_blend_alpha,
        blend_op_alpha,
        write_mask,
    };

    let clear_colors = [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.5, 0.2, 0.25, 0.8],
        [0.5, 0.5, 0.5, 0.6],
    ];

    let mut cmds = Vec::new();
    for i in 0..4 {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[i],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_colors[i],
            rects: Vec::new(),
        });
    }
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: RT_IDS
            .iter()
            .map(|&id| D3d12ExecRenderTarget::mip(id, 0))
            .collect(),
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetBlendFactor([0.5, 0.25, 0.0, 1.0]));
    cmds.push(D3d12ExecCommand::SetTopology(4));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_MRT4,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    for i in 0..4 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: RT_IDS[i],
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: RB_IDS[i],
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
        });
    }

    let rb_bytes = (PITCH * H) as usize;
    let rb_reqs: Vec<(u64, usize)> = RB_IDS.iter().map(|&id| (id, rb_bytes)).collect();
    let res = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &rb_reqs,
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute MRT4 independent blend batch");

    let p0 = read_px(
        find_rb(&res.readback_buffers, RB_IDS[0]),
        PITCH as usize,
        2,
        2,
    );
    let p1 = read_px(
        find_rb(&res.readback_buffers, RB_IDS[1]),
        PITCH as usize,
        2,
        2,
    );
    let p2 = read_px(
        find_rb(&res.readback_buffers, RB_IDS[2]),
        PITCH as usize,
        2,
        2,
    );
    let p3 = read_px(
        find_rb(&res.readback_buffers, RB_IDS[3]),
        PITCH as usize,
        2,
        2,
    );

    assert_rgba_close(p0, [51, 102, 153, 204], 2, "RT0 opaque replace");
    assert_rgba_close(p1, [128, 128, 0, 128], 2, "RT1 alpha blend");
    assert_rgba_close(p2, [191, 51, 191, 204], 2, "RT2 additive + R/B mask");
    assert_rgba_close(
        p3,
        [26, 89, 128, 153],
        2,
        "RT3 rev-sub blend factor + RGB mask",
    );

    eprintln!(
        "[entry301_mrt_blend] PASS on {dev_name}: RT0={p0:?}, RT1={p1:?}, RT2={p2:?}, RT3={p3:?}"
    );
}

#[test]
fn srv_mip_range_and_sampler_minlod_bias_aniso_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry301_minlod] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let aniso_ok = dev.supports_sampler_anisotropy();
    let max_aniso = dev.max_sampler_anisotropy();
    let max_bias = dev.max_sampler_lod_bias();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const TEX_W: u32 = 8;
    const TEX_H: u32 = 8;
    const RT_W: u32 = 8;
    const RT_H: u32 = 8;
    const PITCH: u32 = 256;

    const ID_VB: u64 = 1;
    const ID_TEX: u64 = 2;
    const ID_UP_M0: u64 = 3;
    const ID_UP_M1: u64 = 4;
    const ID_UP_M2: u64 = 5;
    const ID_UP_M3: u64 = 6;
    const PSO_SAMPLE: u64 = 300;

    let mip_colors = [
        [255u8, 0, 0, 255],   // mip 0 (8x8): red
        [0u8, 255, 0, 255],   // mip 1 (4x4): green
        [0u8, 0, 255, 255],   // mip 2 (2x2): blue
        [255u8, 255, 0, 255], // mip 3 (1x1): yellow
    ];

    // Fullscreen quad (two triangles) with UVs in [0, 1] matching the 8x8 texture 1:1.
    let vb_bytes = f32_slice_to_bytes(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, -1.0, 0.0, 1.0, 1.0, 0.0, //
        1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
    ]);

    let up_m0 = solid_rgba_rows(8, 8, PITCH, mip_colors[0]);
    let up_m1 = solid_rgba_rows(4, 4, PITCH, mip_colors[1]);
    let up_m2 = solid_rgba_rows(2, 2, PITCH, mip_colors[2]);
    let up_m3 = solid_rgba_rows(1, 1, PITCH, mip_colors[3]);

    struct Case {
        name: &'static str,
        most_detailed_mip: u32,
        mip_levels: u32,
        filter: u32,
        max_anisotropy: u32,
        mip_lod_bias: f32,
        min_lod: f32,
        max_lod: f32,
        expected: [u8; 4],
    }

    let cases = [
        Case {
            name: "sampler_minlod_0",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x00, // MIN_MAG_MIP_POINT
            max_anisotropy: 1,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            expected: mip_colors[0],
        },
        Case {
            name: "sampler_minlod_1",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x00,
            max_anisotropy: 1,
            mip_lod_bias: 0.0,
            min_lod: 1.0,
            max_lod: 1.0,
            expected: mip_colors[1],
        },
        Case {
            name: "sampler_minlod_2",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x00,
            max_anisotropy: 1,
            mip_lod_bias: 0.0,
            min_lod: 2.0,
            max_lod: 2.0,
            expected: mip_colors[2],
        },
        Case {
            name: "sampler_lod_bias_3",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x00,
            max_anisotropy: 1,
            mip_lod_bias: 3.0,
            min_lod: 0.0,
            max_lod: 3.0,
            expected: mip_colors[3],
        },
        Case {
            name: "srv_base_mip_1_single",
            most_detailed_mip: 1,
            mip_levels: 1,
            filter: 0x00,
            max_anisotropy: 1,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            expected: mip_colors[1],
        },
        Case {
            name: "srv_base_mip_2_range_2_plus_minlod_1",
            most_detailed_mip: 2,
            mip_levels: 2,
            filter: 0x00,
            max_anisotropy: 1,
            mip_lod_bias: 0.0,
            min_lod: 1.0,
            max_lod: 1.0,
            expected: mip_colors[3],
        },
        Case {
            name: "aniso_clamped_over_limit_and_neg_minlod",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x55, // D3D12_FILTER_ANISOTROPIC
            max_anisotropy: 64,
            mip_lod_bias: 0.0,
            min_lod: -f32::MAX,
            max_lod: 0.0,
            expected: mip_colors[0],
        },
        Case {
            name: "aniso_extreme_bias_clamped_to_max_mip",
            most_detailed_mip: 0,
            mip_levels: 4,
            filter: 0x55,
            max_anisotropy: 16,
            mip_lod_bias: 100.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            expected: mip_colors[3],
        },
    ];

    let mut resources = vec![
        D3d12ExecResourceSpec {
            id: ID_VB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 4,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_M0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up_m0.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_M1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up_m1.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_M2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up_m2.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_M3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up_m3.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
    ];

    let mut rb_ids = Vec::with_capacity(cases.len());
    for i in 0..cases.len() {
        let rt_id = 100 + i as u64;
        let rb_id = 200 + i as u64;
        rb_ids.push(rb_id);
        resources.push(D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: RT_W,
                height: RT_H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * RT_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
    }

    let pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_SAMPLE,
        vs_spirv: build_vs_pos_uv(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_fs_sample_tex_2d()),
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 1, // TextureSrv
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 3, // Sampler
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
        ],
        vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
        input_elements: vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 2,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: 16, // R32G32_FLOAT
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        num_rts: 1,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
        sample_count: 1,
        cull_mode: 1,
        front_ccw: false,
        fill_mode: 3,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_clamp_enable: false,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_op(),
        back_stencil: default_stencil_op(),
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
    };

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M0,
            src_offset: 0,
            row_pitch: PITCH,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M1,
            src_offset: 0,
            row_pitch: PITCH,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: 2,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M2,
            src_offset: 0,
            row_pitch: PITCH,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: 3,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M3,
            src_offset: 0,
            row_pitch: PITCH,
            width: 1,
            height: 1,
            depth: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 24)],
        },
    ];

    for (i, case) in cases.iter().enumerate() {
        let rt_id = 100 + i as u64;
        let rb_id = 200 + i as u64;
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 1,
                    stages: 0x10, // VK_SHADER_STAGE_FRAGMENT_BIT
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(
                        ID_TEX,
                        case.most_detailed_mip,
                        case.mip_levels,
                    ),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 3,
                    stages: 0x10, // VK_SHADER_STAGE_FRAGMENT_BIT
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: case.filter,
                        address_u: 3,
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: case.mip_lod_bias,
                        max_anisotropy: case.max_anisotropy,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: case.min_lod,
                        max_lod: case.max_lod,
                    },
                },
            ],
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: PITCH,
            width: RT_W,
            height: RT_H,
        });
    }

    let uploads = [
        (ID_VB, vb_bytes.as_slice()),
        (ID_UP_M0, up_m0.as_slice()),
        (ID_UP_M1, up_m1.as_slice()),
        (ID_UP_M2, up_m2.as_slice()),
        (ID_UP_M3, up_m3.as_slice()),
    ];
    let rb_bytes = (PITCH * RT_H) as usize;
    let rb_reqs: Vec<(u64, usize)> = rb_ids.iter().map(|&id| (id, rb_bytes)).collect();

    let res = exec
        .execute_batch(&resources, &uploads, &rb_reqs, &[pso], &[], &cmds, None)
        .expect("execute SRV mip & sampler minLod batch");

    for (i, case) in cases.iter().enumerate() {
        let rb = find_rb(&res.readback_buffers, rb_ids[i]);
        let px = read_px(rb, PITCH as usize, 4, 4);
        assert_rgba_close(px, case.expected, 1, case.name);
    }

    eprintln!(
        "[entry301_minlod] PASS on {dev_name}: {} cases verified (samplerAnisotropy={aniso_ok}, maxAnisotropy={max_aniso}, maxLodBias={max_bias})",
        cases.len()
    );
}
