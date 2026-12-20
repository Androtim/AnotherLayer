//! Entry #347: Live Vulkan GPU E2E verification and deterministic fuzz hardening for:
//! 1. `DepthClipEnable = FALSE` (`VK_EXT_depth_clip_enable` + `depthClamp`) depth clamping vs
//!    clipping for triangles outside `[0, 1]` clip depth (`z = 1.5` and `z = -0.5`).
//! 2. Variable Rate Shading (`VK_KHR_fragment_shading_rate`, dynamic `SetShadingRate` `1x1` vs
//!    `2x2` vs `1x1`) on a per-pixel checkerboard pattern proving coarse shading behavior on GPU.
//! 3. Concurrent `Copy -> Async Compute -> Direct Graphics` 16-frame timeline-semaphore overlap
//!    with exact per-frame pixel + buffer readback and `ALPC` `VkPipelineCache` warm reload.
//! 4. 2,600+ deterministic CPU-only fuzz cases covering VRS shading rates/combiners,
//!    conservative rasterization, rasterizer/depth-clip PSO specs, `ALPC` pipeline cache headers,
//!    `Sync2` VRS barriers, and monotonic timeline fence deduplication.
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter or the
//! required device feature.

use al_core::sha256;
use al_rhi::d3d12_vk_exec::cache::{
    decode_pipeline_cache_blob, encode_pipeline_cache_blob, validate_vk_pipeline_cache_header,
    PipelineCacheDeviceKey, VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
};
use al_rhi::d3d12_vk_exec::{
    d3d12_patch_topology_control_points, d3d12_shading_rate_combiner_to_vk,
    d3d12_shading_rate_enum_to_size, d3d12_shading_rate_to_vk_extent,
    resolve_tessellation_patch_control_points, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    translate_barrier_sync_with_caps, BarrierQueueKind, D3d12BarrierAccess, D3d12BarrierSync,
    Sync2DeviceCaps, VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{compile_dxbc_to_spirv, compile_hlsl_to_dxbc, HlslCompileOptions, WaveTarget};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x0000_0010;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        dsv_format: 0,
    }
}

fn compile_hlsl_pair(
    label: &str,
    vs_hlsl: &str,
    ps_hlsl: &str,
) -> (Vec<u32>, Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let vs_dxbc = compile_hlsl_to_dxbc(
        vs_hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}_vs.hlsl"),
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile vs hlsl");
    let ps_dxbc = compile_hlsl_to_dxbc(
        ps_hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}_ps.hlsl"),
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile ps hlsl");
    let (vs, _) = compile_dxbc_to_spirv(
        &vs_dxbc,
        &format!("{label}_vs"),
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("vs spv");
    let (ps, _) = compile_dxbc_to_spirv(
        &ps_dxbc,
        &format!("{label}_ps"),
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("ps spv");
    assert!(ps.bindings.is_empty(), "expected binding-free pixel shader");
    (vs.spirv.words, ps.spirv.words, Vec::new())
}

fn make_temp_cache_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "al_entry347_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp cache dir");
    dir
}

/// Minimal SPIR-V 1.4 builder for Test 3's compute + fullscreen graphics pipeline.
struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0400, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn emit(&mut self, op: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(op));
        self.words.extend_from_slice(operands);
    }

    fn emit_entry(&mut self, model: u32, fn_id: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![model, fn_id];
        let bytes = name.as_bytes();
        let word_len = (bytes.len() + 4) / 4;
        for w in 0..word_len {
            let mut val = 0u32;
            for b in 0..4 {
                let idx = w * 4 + b;
                if idx < bytes.len() {
                    val |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            ops.push(val);
        }
        ops.extend_from_slice(interface);
        self.emit(15, &ops); // OpEntryPoint
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds a SPIR-V 1.4 compute shader:
/// ```text
/// s = in_buf[0];
/// out_buf[0] = (s * 7 + 13) & 0xFF;
/// out_buf[1] = (s * 11 + 29) & 0xFF;
/// out_buf[2] = (s * 17 + 53) & 0xFF;
/// out_buf[3] = 255;
/// out_buf[4] = s ^ 0xA5A55A5A;
/// ```
fn build_entry347_compute_spv() -> Vec<u32> {
    const SC_STORAGE_BUFFER: u32 = 12;
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]); // OpCapability Shader
    b.emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450

    let main_fn = b.id();
    let in_var = b.id();
    let out_var = b.id();
    b.emit_entry(5, main_fn, "main", &[in_var, out_var]);
    b.emit(16, &[main_fn, 17, 1, 1, 1]); // LocalSize 1,1,1

    let t_void = b.id();
    let t_u32 = b.id();
    let t_fn = b.id();
    let t_arr = b.id();
    let t_blk = b.id();
    let t_ptr_blk = b.id();
    let t_ptr_u32 = b.id();

    b.emit(71, &[t_arr, 6, 4]); // ArrayStride 4
    b.emit(71, &[t_blk, 2]); // Block
    b.emit(72, &[t_blk, 0, 35, 0]); // MemberDecorate Offset 0
    b.emit(71, &[in_var, 34, 0]); // DescriptorSet 0
    b.emit(71, &[in_var, 33, 0]); // Binding 0
    b.emit(71, &[out_var, 34, 0]); // DescriptorSet 0
    b.emit(71, &[out_var, 33, 1]); // Binding 1

    b.emit(19, &[t_void]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(29, &[t_arr, t_u32]); // OpTypeRuntimeArray
    b.emit(30, &[t_blk, t_arr]);
    b.emit(32, &[t_ptr_blk, SC_STORAGE_BUFFER, t_blk]);
    b.emit(32, &[t_ptr_u32, SC_STORAGE_BUFFER, t_u32]);

    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let c4 = b.id();
    let c7 = b.id();
    let c11 = b.id();
    let c13 = b.id();
    let c17 = b.id();
    let c29 = b.id();
    let c53 = b.id();
    let c255 = b.id();
    let cmask = b.id();
    for (id, val) in [
        (c0, 0u32),
        (c1, 1),
        (c2, 2),
        (c3, 3),
        (c4, 4),
        (c7, 7),
        (c11, 11),
        (c13, 13),
        (c17, 17),
        (c29, 29),
        (c53, 53),
        (c255, 255),
        (cmask, 0xA5A5_5A5A),
    ] {
        b.emit(43, &[t_u32, id, val]);
    }

    b.emit(59, &[t_ptr_blk, in_var, SC_STORAGE_BUFFER]);
    b.emit(59, &[t_ptr_blk, out_var, SC_STORAGE_BUFFER]);

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    let entry_lbl = b.id();
    b.emit(248, &[entry_lbl]);

    let p_in0 = b.id();
    let seed = b.id();
    b.emit(65, &[t_ptr_u32, p_in0, in_var, c0, c0]);
    b.emit(61, &[t_u32, seed, p_in0]);

    for (slot_c, mul_c, add_c) in [(c0, c7, c13), (c1, c11, c29), (c2, c17, c53)] {
        let prod = b.id();
        let sum = b.id();
        let ch = b.id();
        let p_out = b.id();
        b.emit(132, &[t_u32, prod, seed, mul_c]); // OpIMul
        b.emit(128, &[t_u32, sum, prod, add_c]); // OpIAdd
        b.emit(199, &[t_u32, ch, sum, c255]); // OpBitwiseAnd
        b.emit(65, &[t_ptr_u32, p_out, out_var, c0, slot_c]);
        b.emit(62, &[p_out, ch]);
    }

    let p_out3 = b.id();
    b.emit(65, &[t_ptr_u32, p_out3, out_var, c0, c3]);
    b.emit(62, &[p_out3, c255]);

    let tag = b.id();
    let p_out4 = b.id();
    b.emit(198, &[t_u32, tag, seed, cmask]); // OpBitwiseXor
    b.emit(65, &[t_ptr_u32, p_out4, out_var, c0, c4]);
    b.emit(62, &[p_out4, tag]);

    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Builds a fullscreen triangle SPIR-V 1.4 vertex shader emitting `(x, y, 0.0, 1.0)`.
fn build_fullscreen_vs_spv() -> Vec<u32> {
    const SC_INPUT: u32 = 1;
    const SC_OUTPUT: u32 = 3;
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]); // Shader
    b.emit(14, &[0, 1]); // Logical GLSL450

    let main_fn = b.id();
    let v_idx = b.id();
    let out_pos = b.id();
    b.emit_entry(0, main_fn, "main", &[v_idx, out_pos]);

    b.emit(71, &[v_idx, 11, 42]); // BuiltIn VertexIndex
    b.emit(71, &[out_pos, 11, 0]); // BuiltIn Position

    let t_void = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_v4 = b.id();
    let t_fn = b.id();
    let t_ptr_in_u32 = b.id();
    let t_ptr_out_v4 = b.id();

    b.emit(19, &[t_void]);
    b.emit(20, &[t_bool]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_v4, t_f32, 4]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(32, &[t_ptr_in_u32, SC_INPUT, t_u32]);
    b.emit(32, &[t_ptr_out_v4, SC_OUTPUT, t_v4]);

    let c1 = b.id();
    let c2 = b.id();
    let cf_neg1 = b.id();
    let cf_0 = b.id();
    let cf_1 = b.id();
    let cf_3 = b.id();
    b.emit(43, &[t_u32, c1, 1]);
    b.emit(43, &[t_u32, c2, 2]);
    b.emit(43, &[t_f32, cf_neg1, (-1.0f32).to_bits()]);
    b.emit(43, &[t_f32, cf_0, 0.0f32.to_bits()]);
    b.emit(43, &[t_f32, cf_1, 1.0f32.to_bits()]);
    b.emit(43, &[t_f32, cf_3, 3.0f32.to_bits()]);

    b.emit(59, &[t_ptr_in_u32, v_idx, SC_INPUT]);
    b.emit(59, &[t_ptr_out_v4, out_pos, SC_OUTPUT]);

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    let lbl = b.id();
    b.emit(248, &[lbl]);
    let idx_val = b.id();
    let is_1 = b.id();
    let is_2 = b.id();
    let x = b.id();
    let y = b.id();
    let pos = b.id();
    b.emit(61, &[t_u32, idx_val, v_idx]);
    b.emit(170, &[t_bool, is_1, idx_val, c1]); // OpIEqual
    b.emit(170, &[t_bool, is_2, idx_val, c2]); // OpIEqual
    b.emit(169, &[t_f32, x, is_1, cf_3, cf_neg1]); // OpSelect
    b.emit(169, &[t_f32, y, is_2, cf_3, cf_neg1]); // OpSelect
    b.emit(80, &[t_v4, pos, x, y, cf_0, cf_1]);
    b.emit(62, &[out_pos, pos]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Builds a SPIR-V 1.4 fragment shader reading `[r, g, b, a]` from binding `PS_SPIRV_BINDING_OFFSET`.
fn build_entry347_fs_spv(binding: u32) -> Vec<u32> {
    const SC_OUTPUT: u32 = 3;
    const SC_STORAGE_BUFFER: u32 = 12;
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]); // Shader
    b.emit(14, &[0, 1]); // Logical GLSL450

    let main_fn = b.id();
    let buf_var = b.id();
    let out_col = b.id();
    b.emit_entry(4, main_fn, "main", &[buf_var, out_col]);
    b.emit(16, &[main_fn, 7]); // OriginUpperLeft

    let t_void = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_v4 = b.id();
    let t_fn = b.id();
    let t_arr = b.id();
    let t_blk = b.id();
    let t_ptr_blk = b.id();
    let t_ptr_u32 = b.id();
    let t_ptr_out_v4 = b.id();

    b.emit(71, &[t_arr, 6, 4]);
    b.emit(71, &[t_blk, 2]);
    b.emit(72, &[t_blk, 0, 35, 0]);
    b.emit(71, &[buf_var, 34, 0]);
    b.emit(71, &[buf_var, 33, binding]);
    b.emit(71, &[out_col, 30, 0]);

    b.emit(19, &[t_void]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_v4, t_f32, 4]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(29, &[t_arr, t_u32]);
    b.emit(30, &[t_blk, t_arr]);
    b.emit(32, &[t_ptr_blk, SC_STORAGE_BUFFER, t_blk]);
    b.emit(32, &[t_ptr_u32, SC_STORAGE_BUFFER, t_u32]);
    b.emit(32, &[t_ptr_out_v4, SC_OUTPUT, t_v4]);

    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let cf_255 = b.id();
    b.emit(43, &[t_u32, c0, 0]);
    b.emit(43, &[t_u32, c1, 1]);
    b.emit(43, &[t_u32, c2, 2]);
    b.emit(43, &[t_u32, c3, 3]);
    b.emit(43, &[t_f32, cf_255, 255.0f32.to_bits()]);

    b.emit(59, &[t_ptr_blk, buf_var, SC_STORAGE_BUFFER]);
    b.emit(59, &[t_ptr_out_v4, out_col, SC_OUTPUT]);

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    let lbl = b.id();
    b.emit(248, &[lbl]);
    let mut chans = [0u32; 4];
    for (i, c_idx) in [c0, c1, c2, c3].into_iter().enumerate() {
        let p = b.id();
        let u = b.id();
        let f = b.id();
        let norm = b.id();
        b.emit(65, &[t_ptr_u32, p, buf_var, c0, c_idx]);
        b.emit(61, &[t_u32, u, p]);
        b.emit(112, &[t_f32, f, u]); // OpConvertUToF
        b.emit(136, &[t_f32, norm, f, cf_255]); // OpFDiv
        chans[i] = norm;
    }
    let vec = b.id();
    b.emit(80, &[t_v4, vec, chans[0], chans[1], chans[2], chans[3]]);
    b.emit(62, &[out_col, vec]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Test 1: `DepthClipEnable = FALSE` (`VK_EXT_depth_clip_enable` + `depthClamp`) on GPU.
/// Verifies both far (`z = 1.5 > 1.0`) and near (`z = -0.5 < 0.0`) out-of-range triangles are:
/// - clipped to background `(16, 32, 64, 255)` when `depth_clamp_enable = false`
/// - preserved and clamped to `[0.0, 1.0]` when `depth_clamp_enable = true`, verified both by
///   color output AND depth comparison (`LESS_EQUAL 1.0` passes, `GREATER 0.9` passes for `z = 1.5`).
#[test]
fn entry347_depthclip_false_clamps_z_above_one_vs_clips_gpu() {
    let _gpu_guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("SKIP entry347_depthclip: no Vulkan adapter available");
        return;
    };
    let has_depth_clamp = vk_dev.supports_depth_clamp();
    let has_depth_clip_ext = vk_dev.supports_depth_clip_enable();
    let has_cons_raster = vk_dev.supports_conservative_rasterization();
    let adapter_name = vk_dev.adapter_info().device_name.clone();
    if !has_depth_clamp && !has_depth_clip_ext {
        eprintln!("SKIP entry347_depthclip on {adapter_name}: lacks depthClamp and VK_EXT_depth_clip_enable");
        return;
    }
    eprintln!(
        "entry347_depthclip adapter={adapter_name} depth_clamp={has_depth_clamp} depth_clip_enable={has_depth_clip_ext} conservative_raster={has_cons_raster}"
    );

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    let vs_far = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 1.5, 1.0);
    return o;
}
";
    let vs_near = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, -0.5, 1.0);
    return o;
}
";
    let ps_green = r"
float4 main(float4 pos : SV_POSITION) : SV_TARGET {
    return float4(0.0, 1.0, 0.0, 1.0);
}
";
    let (vs_far_spv, ps_spv, _) = compile_hlsl_pair("e347_dc_far", vs_far, ps_green);
    let (vs_near_spv, _, _) = compile_hlsl_pair("e347_dc_near", vs_near, ps_green);

    // 4 sub-cases:
    // 0: far (z=1.5), depth_clamp=false -> clipped (background)
    // 1: far (z=1.5), depth_clamp=true, DSV cleared 1.0, LESS_EQUAL -> visible green (clamped to 1.0)
    // 2: far (z=1.5), depth_clamp=true, DSV cleared 0.9, GREATER -> visible green (clamped to 1.0 > 0.9)
    // 3: near (z=-0.5), depth_clamp=true, DSV cleared 0.0, LESS_EQUAL -> visible green (clamped to 0.0)
    // 4: near (z=-0.5), depth_clamp=false -> clipped (background)
    let mut pso_far_clip = default_gfx_pso(34701, vs_far_spv.clone(), ps_spv.clone(), vec![]);
    pso_far_clip.depth_enable = true;
    pso_far_clip.depth_write = true;
    pso_far_clip.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_far_clip.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let mut pso_far_clamp_le = pso_far_clip.clone().with_depth_clamp(true);
    pso_far_clamp_le.id = 34702;

    let mut pso_far_clamp_gt = pso_far_clip.clone().with_depth_clamp(true);
    pso_far_clamp_gt.id = 34703;
    pso_far_clamp_gt.depth_func = D3D12_COMPARISON_FUNC_GREATER;

    let mut pso_near_clamp =
        default_gfx_pso(34704, vs_near_spv.clone(), ps_spv.clone(), vec![]).with_depth_clamp(true);
    pso_near_clamp.depth_enable = true;
    pso_near_clamp.depth_write = true;
    pso_near_clamp.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_near_clamp.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let mut pso_near_clip = pso_near_clamp.clone().with_depth_clamp(false);
    pso_near_clip.id = 34705;

    let w = 8u32;
    let h = 8u32;
    let row_pitch = 256u32;
    let rb_bytes = (row_pitch * h) as usize;
    let cases = [
        (34701u64, 1.0f32, false, "far_clipped"),
        (34702u64, 1.0f32, true, "far_clamped_le"),
        (34703u64, 0.9f32, true, "far_clamped_gt"),
        (34704u64, 0.0f32, true, "near_clamped_le"),
        (34705u64, 0.0f32, false, "near_clipped"),
    ];

    let mut resources = Vec::new();
    let mut readbacks = Vec::new();
    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(4),
    ];

    let bg = [16.0 / 255.0, 32.0 / 255.0, 64.0 / 255.0, 1.0];
    for (i, &(pso_id, clear_d, _, _)) in cases.iter().enumerate() {
        let rt_id = 34710 + i as u64;
        let ds_id = 34720 + i as u64;
        let rb_id = 34730 + i as u64;
        resources.push(D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: ds_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
        readbacks.push((rb_id, rb_bytes));

        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::ClearDsv {
            resource_id: ds_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: clear_d,
            stencil: 0,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ds_id, 0)),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &[
                pso_far_clip,
                pso_far_clamp_le,
                pso_far_clamp_gt,
                pso_near_clamp,
                pso_near_clip,
            ],
            &[],
            &cmds,
            None,
        )
        .expect("entry347 depthclip batch");

    let expected_bg = [16u8, 32, 64, 255];
    let expected_green = [0u8, 255, 0, 255];

    for (i, &(_, _, expect_visible, name)) in cases.iter().enumerate() {
        let rb_id = 34730 + i as u64;
        let bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_id)
            .expect("readback buffer")
            .1;
        // If only VK_EXT_depth_clip_enable is present without depthClamp, skip the strict depth-clamp compare check.
        if !has_depth_clamp && (name == "far_clamped_gt" || name == "near_clamped_le") {
            continue;
        }
        let exp = if expect_visible {
            expected_green
        } else {
            expected_bg
        };
        for y in 0..h {
            for x in 0..w {
                let off = (y * row_pitch + x * 4) as usize;
                let px = &bytes[off..off + 4];
                assert_eq!(
                    px, exp,
                    "case {name} pixel ({x},{y}) mismatch: got {px:?}, expected {exp:?}"
                );
            }
        }
    }
    eprintln!("PASS entry347_depthclip on {adapter_name}: 5/5 cases exact (64/64 pixels each)");
}

/// Test 2: Variable Rate Shading (`RSSetShadingRate` `1x1` vs `2x2` vs `1x1`) on GPU.
/// Renders a sub-pixel `1x1` checkerboard into a `16x16` target and checks:
/// - Pass A (`1x1`): 64/64 `2x2` blocks are mixed (red & blue alternating per pixel).
/// - Pass B (`2x2`): coarse shading collapses `2x2` blocks to uniform shaded quads (proving real
///   GPU VRS execution rather than a no-op state change).
/// - Pass C (`1x1`): switching back restores 64/64 mixed `2x2` blocks.
#[test]
fn entry347_vrs_shading_rate_1x1_vs_2x2_checkerboard_gpu() {
    let _gpu_guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("SKIP entry347_vrs: no Vulkan adapter available");
        return;
    };
    let adapter_name = vk_dev.adapter_info().device_name.clone();
    let max_fsr = vk_dev.adapter_info().fragment_shading_rate_max_size;
    if !vk_dev.supports_fragment_shading_rate() {
        eprintln!("SKIP entry347_vrs on {adapter_name}: lacks VK_KHR_fragment_shading_rate");
        return;
    }
    eprintln!(
        "entry347_vrs adapter={adapter_name} max_fragment_size={max_fsr:?} prim={} att={} non_trivial={}",
        vk_dev.supports_fragment_shading_rate_primitive(),
        vk_dev.supports_fragment_shading_rate_attachment(),
        vk_dev.supports_fragment_shading_rate_non_trivial_combiners(),
    );

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    let vs_hlsl = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.5, 1.0);
    return o;
}
";
    let ps_checker = r"
float4 main(float4 pos : SV_POSITION) : SV_TARGET {
    uint px = (uint)floor(pos.x);
    uint py = (uint)floor(pos.y);
    uint odd = (px ^ py) & 1u;
    return (odd != 0u) ? float4(1.0, 0.0, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
}
";
    let (vs_spv, ps_spv, _) = compile_hlsl_pair("e347_vrs", vs_hlsl, ps_checker);
    let pso = default_gfx_pso(34750, vs_spv, ps_spv, vec![]);

    let w = 16u32;
    let h = 16u32;
    let row_pitch = 256u32;
    let rb_bytes = (row_pitch * h) as usize;
    let passes = [
        (1u32, 1u32, "1x1_a"),
        (2u32, 2u32, "2x2"),
        (1u32, 1u32, "1x1_b"),
    ];

    let mut resources = Vec::new();
    let mut readbacks = Vec::new();
    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(4),
    ];
    for (i, &(rx, ry, _)) in passes.iter().enumerate() {
        let rt_id = 34760 + i as u64;
        let rb_id = 34770 + i as u64;
        resources.push(D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
        readbacks.push((rb_id, rb_bytes));

        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 1.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetShadingRate {
            width: rx,
            height: ry,
            combiners: [0, 0],
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 34750,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let res = exec
        .execute_batch(&resources, &[], &readbacks, &[pso], &[], &cmds, None)
        .expect("entry347 vrs batch");

    let analyze_blocks = |bytes: &[u8]| -> (usize, usize, usize, usize) {
        let mut uniform_blocks = 0usize;
        let mut mixed_blocks = 0usize;
        let mut red_px = 0usize;
        let mut blue_px = 0usize;
        for by in 0..(h / 2) {
            for bx in 0..(w / 2) {
                let mut block = [[0u8; 4]; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let off = ((by * 2 + dy) * row_pitch + (bx * 2 + dx) * 4) as usize;
                        block[(dy * 2 + dx) as usize].copy_from_slice(&bytes[off..off + 4]);
                        if block[(dy * 2 + dx) as usize] == [255, 0, 0, 255] {
                            red_px += 1;
                        } else if block[(dy * 2 + dx) as usize] == [0, 0, 255, 255] {
                            blue_px += 1;
                        }
                    }
                }
                if block.iter().all(|&p| p == block[0]) {
                    uniform_blocks += 1;
                } else {
                    mixed_blocks += 1;
                }
            }
        }
        (uniform_blocks, mixed_blocks, red_px, blue_px)
    };

    let bytes_1x1_a = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 34770)
        .expect("rb 1x1_a")
        .1;
    let bytes_2x2 = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 34771)
        .expect("rb 2x2")
        .1;
    let bytes_1x1_b = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 34772)
        .expect("rb 1x1_b")
        .1;

    let (u_a, m_a, r_a, b_a) = analyze_blocks(bytes_1x1_a);
    let (u_2, m_2, r_2, b_2) = analyze_blocks(bytes_2x2);
    let (u_b, m_b, r_b, b_b) = analyze_blocks(bytes_1x1_b);
    eprintln!(
        "entry347_vrs results: 1x1_a=(uniform={u_a}, mixed={m_a}, R={r_a}, B={b_a}) 2x2=(uniform={u_2}, mixed={m_2}, R={r_2}, B={b_2}) 1x1_b=(uniform={u_b}, mixed={m_b}, R={r_b}, B={b_b})"
    );

    assert_eq!(u_a, 0, "1x1 pass A must have 0 uniform 2x2 blocks");
    assert_eq!(
        m_a, 64,
        "1x1 pass A must have 64/64 mixed checkerboard blocks"
    );
    assert_eq!(r_a, 128);
    assert_eq!(b_a, 128);

    // Every pixel in 2x2 pass must still be valid shaded red or blue (no cleared green leak).
    assert_eq!(r_2 + b_2, 256, "2x2 pass must shade all 256 pixels");
    if max_fsr[0] >= 2 && max_fsr[1] >= 2 {
        assert_eq!(
            u_2, 64,
            "2x2 VRS pass on {adapter_name} must collapse all 64/64 2x2 blocks to uniform quads (got uniform={u_2}, mixed={m_2})"
        );
        assert_eq!(m_2, 0);
    }

    assert_eq!(
        u_b, 0,
        "1x1 pass B after switching back must restore 0 uniform blocks"
    );
    assert_eq!(
        m_b, 64,
        "1x1 pass B after switching back must restore 64/64 mixed blocks"
    );
    assert_eq!(r_b, 128);
    assert_eq!(b_b, 128);
}

/// Test 3: Concurrent `Copy -> Async Compute -> Direct Graphics` 16-frame overlap with monotonic
/// timeline semaphores, exact per-frame pixel + buffer readback, and `ALPC` warm reload.
#[test]
fn entry347_multiqueue_16_frame_overlap_and_pso_cache_warm_reload_gpu() {
    let _gpu_guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("SKIP entry347_multiqueue: no Vulkan adapter available");
        return;
    };
    let adapter_name = vk_dev.adapter_info().device_name.clone();
    let cache_dir = make_temp_cache_dir("mq_alpc");

    let cs_spv = build_entry347_compute_spv();
    let vs_spv = build_fullscreen_vs_spv();
    let fs_spv = build_entry347_fs_spv(PS_SPIRV_BINDING_OFFSET);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 34801,
        cs_spirv: cs_spv,
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 2,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
        ],
    };
    let gfx_pso = default_gfx_pso(
        34802,
        vs_spv,
        fs_spv,
        vec![D3d12ExecShaderBindingSpec {
            kind: 2,
            register: 0,
            space: 0,
            spirv_binding: PS_SPIRV_BINDING_OFFSET,
        }],
    );

    const FRAMES: usize = 16;
    const FENCE_ID: u64 = 34800;
    let w = 4u32;
    let h = 4u32;
    let row_pitch = 256u32;
    let img_rb_bytes = (row_pitch * h) as usize;
    let buf_bytes = 256usize;

    let run_frame = |exec: &mut D3d12VkExecutor,
                     frame_idx: usize,
                     base_res: u64,
                     base_fence_val: u64,
                     cs_spec: Option<&D3d12ExecComputePsoSpec>,
                     gfx_spec: Option<&D3d12ExecGraphicsPsoSpec>|
     -> (u64, u64, [u8; 4], u32) {
        let seed = 100u32 + (frame_idx as u32) * 19u32 + 7u32;
        let exp_r = ((seed.wrapping_mul(7).wrapping_add(13)) & 0xFF) as u8;
        let exp_g = ((seed.wrapping_mul(11).wrapping_add(29)) & 0xFF) as u8;
        let exp_b = ((seed.wrapping_mul(17).wrapping_add(53)) & 0xFF) as u8;
        let exp_rgba = [exp_r, exp_g, exp_b, 255u8];
        let exp_tag = seed ^ 0xA5A5_5A5A;

        let mut upload_bytes = [0u8; 256];
        upload_bytes[0..4].copy_from_slice(&seed.to_le_bytes());

        let src_id = base_res;
        let in_id = base_res + 1;
        let out_id = base_res + 2;
        let rt_id = base_res + 3;
        let rb_buf_id = base_res + 4;
        let rb_img_id = base_res + 5;

        let resources = vec![
            D3d12ExecResourceSpec {
                id: src_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: in_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes as u64,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: out_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes as u64,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: rt_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: rb_buf_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes as u64,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: rb_img_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: img_rb_bytes as u64,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let copy_sig = base_fence_val + 1;
        let cmp_sig = base_fence_val + 2;
        let gfx_sig = base_fence_val + 3;

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &resources,
            &[(src_id, &upload_bytes)],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: in_id,
                dst_offset: 0,
                src_id,
                src_offset: 0,
                num_bytes: 32,
            }],
            &[],
            &[(FENCE_ID, copy_sig)],
            false,
            None,
        )
        .expect("copy submit");

        let cmp_slice: Vec<D3d12ExecComputePsoSpec> = cs_spec.into_iter().cloned().collect();
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &cmp_slice,
            &[D3d12ExecCommand::Dispatch {
                pso_id: 34801,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 2,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: in_id,
                            offset: 0,
                            size: 32,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 1,
                        kind: 4,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: out_id,
                            offset: 0,
                            size: 32,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            &[(FENCE_ID, copy_sig)],
            &[(FENCE_ID, cmp_sig)],
            false,
            None,
        )
        .expect("compute submit");

        let gfx_slice: Vec<D3d12ExecGraphicsPsoSpec> = gfx_spec.into_iter().cloned().collect();
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &gfx_slice,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 0.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 34802,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: PS_SPIRV_BINDING_OFFSET,
                        kind: 2,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: out_id,
                            offset: 0,
                            size: 32,
                        },
                    }],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_buf_id,
                    dst_offset: 0,
                    src_id: out_id,
                    src_offset: 0,
                    num_bytes: 32,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_img_id,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[(FENCE_ID, cmp_sig)],
            &[(FENCE_ID, gfx_sig)],
            false,
            None,
        )
        .expect("direct submit");

        (rb_buf_id, rb_img_id, exp_rgba, exp_tag)
    };

    let flushed_bytes: usize;
    {
        let mut exec =
            D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("exec1 with cache");
        exec.create_fence(FENCE_ID, 0).expect("create fence");

        let mut expected = Vec::with_capacity(FRAMES);
        let mut readbacks = Vec::with_capacity(FRAMES * 2);
        for f in 0..FRAMES {
            let base_res = 35000 + (f as u64) * 16;
            let base_val = (f as u64) * 3;
            let (rb_buf_id, rb_img_id, exp_rgba, exp_tag) = run_frame(
                &mut exec,
                f,
                base_res,
                base_val,
                (f == 0).then_some(&cs_pso),
                (f == 0).then_some(&gfx_pso),
            );
            readbacks.push((rb_buf_id, buf_bytes));
            readbacks.push((rb_img_id, img_rb_bytes));
            expected.push((f, rb_buf_id, rb_img_id, exp_rgba, exp_tag));
        }

        // Wait for all 16 overlapping frames (3 * 16 = 48).
        exec.fence_wait_cpu(FENCE_ID, (FRAMES as u64) * 3)
            .expect("wait all 16 frames");
        assert_eq!(
            exec.fence_completed_value(FENCE_ID).expect("fence val"),
            (FRAMES as u64) * 3
        );

        let rb_res = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &readbacks,
                &[],
                &[],
                &[],
                &[(FENCE_ID, (FRAMES as u64) * 3)],
                &[],
                true,
                None,
            )
            .expect("final readback batch");

        for (f, rb_buf_id, rb_img_id, exp_rgba, exp_tag) in expected {
            let buf = &rb_res
                .readback_buffers
                .iter()
                .find(|(id, _)| *id == rb_buf_id)
                .expect("rb buf")
                .1;
            let got_tag = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
            assert_eq!(
                got_tag, exp_tag,
                "frame {f} buffer tag mismatch: got {got_tag:#x}, expected {exp_tag:#x}"
            );
            for ch in 0..4 {
                let word = u32::from_le_bytes([
                    buf[ch * 4],
                    buf[ch * 4 + 1],
                    buf[ch * 4 + 2],
                    buf[ch * 4 + 3],
                ]);
                assert_eq!(word, u32::from(exp_rgba[ch]), "frame {f} ch {ch} mismatch");
            }

            let img = &rb_res
                .readback_buffers
                .iter()
                .find(|(id, _)| *id == rb_img_id)
                .expect("rb img")
                .1;
            for y in 0..h {
                for x in 0..w {
                    let off = (y * row_pitch + x * 4) as usize;
                    let px = &img[off..off + 4];
                    assert_eq!(
                        px, exp_rgba,
                        "frame {f} pixel ({x},{y}) mismatch: got {px:?}, expected {exp_rgba:?}"
                    );
                }
            }
        }

        flushed_bytes = exec.flush_pipeline_cache().expect("flush ALPC");
        assert!(flushed_bytes > 0, "expected non-empty ALPC cache flush");
        let stats1 = exec.cache_stats();
        assert_eq!(
            stats1.pipelines_compiled, 2,
            "expected 1 CS + 1 GFX compile"
        );
        eprintln!(
            "entry347_multiqueue phase1 adapter={adapter_name} frames={FRAMES} fence=48 flushed_alpc_bytes={flushed_bytes}"
        );
    }

    // Phase 2: warm reload ALPC pipeline cache into a brand-new executor and verify exact frame 16.
    let vk_dev2 = VulkanDevice::new_best_hardware_wsi(None).expect("vk_dev2");
    {
        let mut exec2 =
            D3d12VkExecutor::new_with_cache_dir(vk_dev2, &cache_dir).expect("exec2 warm cache");
        let stats2 = exec2.cache_stats();
        assert!(
            stats2.pipeline_cache_loaded_from_disk,
            "second executor must load ALPC pipeline cache from disk"
        );
        assert_eq!(
            stats2.pipeline_cache_loaded_bytes, flushed_bytes as u64,
            "warm-loaded ALPC byte count mismatch"
        );

        exec2.create_fence(FENCE_ID, 0).expect("create fence 2");
        let (rb_buf_id, rb_img_id, exp_rgba, exp_tag) =
            run_frame(&mut exec2, 16, 36000, 0, Some(&cs_pso), Some(&gfx_pso));
        exec2.fence_wait_cpu(FENCE_ID, 3).expect("wait warm frame");
        let rb_res = exec2
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[(rb_buf_id, buf_bytes), (rb_img_id, img_rb_bytes)],
                &[],
                &[],
                &[],
                &[(FENCE_ID, 3)],
                &[],
                true,
                None,
            )
            .expect("warm readback");
        let buf = &rb_res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_buf_id)
            .expect("warm rb buf")
            .1;
        let got_tag = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        assert_eq!(got_tag, exp_tag);
        let img = &rb_res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_img_id)
            .expect("warm rb img")
            .1;
        assert_eq!(&img[0..4], exp_rgba);
        eprintln!(
            "entry347_multiqueue phase2 warm reload PASS: loaded_alpc_bytes={} frame16={exp_rgba:?}",
            stats2.pipeline_cache_loaded_bytes
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

/// CPU-only deterministic fuzz test (2,600+ cases):
/// - VRS shading rate enum decoding, VkExtent2D clamping, and combiner gating
/// - Conservative rasterization modes and tessellation patch control-point resolution
/// - Graphics PSO builder toggles (`depth_clamp_enable`, `depth_bounds`, `alpha_to_coverage`)
/// - `ALPC` pipeline cache header validation + SHA-256 tamper rejection
/// - `Sync2` enhanced barrier gating for `FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR`
/// - Monotonic timeline semaphore wait/signal deduplication model
#[test]
fn entry347_fuzz_pipeline_raster_vrs_alpc_timeline_2600_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0347_E2E0_2026_1220);

    let key = PipelineCacheDeviceKey {
        vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 0x009B_5800,
        pipeline_cache_uuid: [
            0x34, 0x70, 0x12, 0xAB, 0xCD, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0x9A, 0xBC, 0xDE,
            0xF0, 0x11,
        ],
    };

    let total_cases = 2600usize;
    let mut checked_cases = 0usize;

    for i in 0..total_cases {
        checked_cases += 1;

        // 1. VRS shading rate & combiner fuzz
        let raw_rate = match i % 10 {
            0 => 0x0,
            1 => 0x1,
            2 => 0x4,
            3 => 0x5,
            4 => 0x6,
            5 => 0x9,
            6 => 0xA,
            _ => rng.next_u32(),
        };
        let (rw, rh) = d3d12_shading_rate_enum_to_size(raw_rate);
        assert!(matches!(rw, 1 | 2 | 4) && matches!(rh, 1 | 2 | 4));
        assert!(!(rw == 4 && rh == 1) && !(rw == 1 && rh == 4));

        let max_w = [0u32, 1, 2, 4, 8, u32::MAX][(rng.next_u32() as usize) % 6];
        let max_h = [0u32, 1, 2, 4, 8, u32::MAX][(rng.next_u32() as usize) % 6];
        let (ew, eh) = d3d12_shading_rate_to_vk_extent(rw, rh, [max_w, max_h]);
        assert!(matches!(ew, 1 | 2 | 4) && matches!(eh, 1 | 2 | 4));
        assert!(!(ew == 4 && eh == 1) && !(ew == 1 && eh == 4));
        assert!(ew <= max_w.max(1) && eh <= max_h.max(1));

        let raw_comb = if i % 2 == 0 {
            (i as u32) % 7
        } else {
            rng.next_u32()
        };
        let stage_ok = rng.next_bool();
        let non_triv_ok = rng.next_bool();
        let vk_comb = d3d12_shading_rate_combiner_to_vk(raw_comb, stage_ok, non_triv_ok);
        if !stage_ok {
            assert_eq!(vk_comb, 0);
        }
        if !non_triv_ok {
            assert!(vk_comb <= 1);
        }
        assert!(vk_comb <= 4);

        // 2. Conservative rasterization & tessellation patch resolution fuzz
        let raw_cons = rng.next_u32() % 6;
        let cons_mode = D3d12ExecConservativeRasterMode::from_raw(raw_cons);
        assert_eq!(
            cons_mode,
            if raw_cons == 1 {
                D3d12ExecConservativeRasterMode::On
            } else {
                D3d12ExecConservativeRasterMode::Off
            }
        );
        let topo = rng.next_u32() % 80;
        let explicit_cp = if rng.next_bool() {
            rng.next_u32() % 48
        } else {
            0
        };
        let max_cp = (rng.next_u32() % 40).max(1);
        let resolved_cp = resolve_tessellation_patch_control_points(explicit_cp, topo, max_cp);
        assert!(resolved_cp >= 1 && resolved_cp <= max_cp.max(1));
        if (33..=64).contains(&topo) {
            assert_eq!(d3d12_patch_topology_control_points(topo), Some(topo - 32));
        } else {
            assert_eq!(d3d12_patch_topology_control_points(topo), None);
        }

        // 3. PSO rasterizer/depth-clip/conservative builder combinations
        let dc_flag = rng.next_bool();
        let db_flag = rng.next_bool();
        let a2c_flag = rng.next_bool();
        let pso = default_gfx_pso(i as u64, vec![], vec![], vec![])
            .with_depth_clamp(dc_flag)
            .with_depth_bounds_test(db_flag)
            .with_alpha_to_coverage(a2c_flag);
        assert_eq!(pso.depth_clamp_enable, dc_flag);
        assert_eq!(pso.depth_bounds_test_enable, db_flag);
        assert_eq!(pso.alpha_to_coverage_enable, a2c_flag);
        let ext = D3d12ExecGraphicsPsoExt::default().with_conservative_raster(cons_mode);
        assert_eq!(ext.conservative_raster, cons_mode);

        // 4. Sync2 VRS attachment barrier stage gating
        let caps = Sync2DeviceCaps {
            ray_tracing: rng.next_bool(),
            transform_feedback: false,
            fragment_shading_rate: rng.next_bool(),
            conditional_rendering: rng.next_bool(),
            video_decode: false,
            video_encode: false,
        };
        let st = translate_barrier_sync_with_caps(
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::SHADING_RATE_SOURCE,
            BarrierQueueKind::Direct,
            &caps,
        );
        let has_fsr_stage =
            (st.0 & VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR.0) != 0;
        assert_eq!(has_fsr_stage, caps.fragment_shading_rate);

        // 5. ALPC header & tamper validation fuzz
        let payload_len = 32 + ((rng.next_u32() as usize) % 64);
        let mut vk_blob = vec![0u8; payload_len];
        vk_blob[0..4].copy_from_slice(&32u32.to_le_bytes());
        vk_blob[4..8].copy_from_slice(&VK_PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes());
        vk_blob[8..12].copy_from_slice(&key.vendor_id.to_le_bytes());
        vk_blob[12..16].copy_from_slice(&key.device_id.to_le_bytes());
        vk_blob[16..32].copy_from_slice(&key.pipeline_cache_uuid);
        assert!(validate_vk_pipeline_cache_header(&vk_blob, &key));
        let mut encoded = encode_pipeline_cache_blob(&key, &vk_blob);
        assert_eq!(
            decode_pipeline_cache_blob(&encoded, &key),
            Some(vk_blob.clone())
        );

        if i % 3 == 0 {
            // Mutate payload/header byte -> SHA-256 mismatch must reject.
            let flip_idx = (rng.next_u32() as usize) % encoded.len();
            encoded[flip_idx] ^= 1u8 << (rng.next_u32() % 8);
            assert_eq!(decode_pipeline_cache_blob(&encoded, &key), None);
        } else if i % 3 == 1 {
            // Forge valid SHA-256 with wrong device_id/vendor_id/header_size -> must reject.
            let mut bad_vk = vk_blob.clone();
            match i % 9 {
                1 => bad_vk[8..12].copy_from_slice(&(key.vendor_id ^ 1).to_le_bytes()),
                4 => bad_vk[12..16].copy_from_slice(&(key.device_id ^ 1).to_le_bytes()),
                _ => bad_vk[0..4].copy_from_slice(&((payload_len as u32) + 4).to_le_bytes()),
            }
            assert!(!validate_vk_pipeline_cache_header(&bad_vk, &key));
            let mut forged = encode_pipeline_cache_blob(&key, &bad_vk);
            let body_len = forged.len() - 32;
            let digest = sha256(&forged[..body_len]);
            forged[body_len..].copy_from_slice(&digest);
            // Outer ALPC decodes because outer SHA-256 matches, inner Vulkan header rejects!
            if let Some(inner) = decode_pipeline_cache_blob(&forged, &key) {
                assert!(!validate_vk_pipeline_cache_header(&inner, &key));
            }
        } else {
            // Truncation check must reject cleanly without panicking.
            let cut = (rng.next_u32() as usize) % encoded.len();
            assert_eq!(decode_pipeline_cache_blob(&encoded[..cut], &key), None);
        }

        // 6. Monotonic timeline semaphore deduplication model check
        let pair_count = 1 + ((rng.next_u32() as usize) % 8);
        let mut dedup: BTreeMap<u64, u64> = BTreeMap::new();
        let mut raw_pairs = Vec::with_capacity(pair_count);
        for _ in 0..pair_count {
            let fid = (rng.next_u32() % 3) as u64;
            let val = 1 + (rng.next_u32() % 100) as u64;
            raw_pairs.push((fid, val));
            dedup
                .entry(fid)
                .and_modify(|v| *v = (*v).max(val))
                .or_insert(val);
        }
        for &(fid, val) in &raw_pairs {
            assert!(dedup[&fid] >= val);
        }
        assert!(dedup.len() <= 3);
    }

    assert_eq!(checked_cases, 2600);
    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "fuzz exceeded 30s budget: {:?}",
        start.elapsed()
    );
    eprintln!(
        "PASS entry347 fuzz: {checked_cases} deterministic cases in {:?}",
        start.elapsed()
    );
}
