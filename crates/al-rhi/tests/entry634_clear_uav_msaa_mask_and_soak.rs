//! Entry #634: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat` equivalent paths on both
//!    `RWByteAddressBuffer` (`FillBuffer` with `0x11223344`) and `RWTexture2D`
//!    (`ClearTextureRegion` on `RGBA8_UNORM` and `R16G16B16A16_FLOAT` with `[0.25, 0.5, 0.75, 1.0]`),
//!    followed by a compute shader modifying a subset of elements/pixels and readback verifying
//!    every single modified and untouched element/pixel.
//! 2. 4x MSAA `SampleMask` (`0x5`, 2 of 4 samples) and `AlphaToCoverageEnable` (`alpha = 0.5`)
//!    with `ResolveSubresource` onto a `64x64` single-sample `RGBA8_UNORM` target, verifying
//!    half-coverage resolved brightness (~`128/255`) on both halves.
//! 3. 16-frame continuous multi-submit ring soak with per-frame transient CBV upload updates,
//!    compute + graphics passes, fence retirement, per-frame readback verification of a color ramp
//!    and compute marker word, stable memory tracking, and zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry634")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry634_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry634 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry634] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.vendor_id, info.device_id, info.is_discrete
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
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

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    sample_count: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats,
        dsv_format: 0,
    }
}

fn uav_buf_binding(spirv_binding: u32, resource_id: u64, size_bytes: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn uav_image_binding(spirv_binding: u32, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 10,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: 4,
        },
    }
}

fn cbv_binding(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn sample_rgba(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn assert_rgba_near(got: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = got[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch got={got:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn sample_rgba16f(buf: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let lo = buf[off + c * 2];
        let hi = buf[off + c * 2 + 1];
        out[c] = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
    }
    out
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(ids);

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    eprintln!(
        "[entry634 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
    );
}

#[test]
fn entry634_clear_uav_uint_and_float_buffer_and_textures() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("clear_uav") else {
        return;
    };

    const BUF_ID: u64 = 634_101;
    const BUF_RB_ID: u64 = 634_102;
    const TEX8_ID: u64 = 634_103;
    const TEX8_RB_ID: u64 = 634_104;
    const TEX16F_ID: u64 = 634_105;
    const TEX16F_RB_ID: u64 = 634_106;
    const PSO_CS_BUF: u64 = 634_150;
    const PSO_CS_TEX8: u64 = 634_151;
    const PSO_CS_TEX16F: u64 = 634_152;

    const BUF_ELEMS: u32 = 256;
    const BUF_BYTES: u64 = (BUF_ELEMS * 4) as u64;
    const CLEAR_UINT: u32 = 0x1122_3344;

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch8 = aligned_pitch(W * 4);
    let pitch16f = aligned_pitch(W * 8);
    let rb8_bytes = u64::from(pitch8) * u64::from(H);
    let rb16f_bytes = u64::from(pitch16f) * u64::from(H);

    let clear_f32 = [0.25f32, 0.5f32, 0.75f32, 1.0f32];
    let clear_bits = [
        clear_f32[0].to_bits(),
        clear_f32[1].to_bits(),
        clear_f32[2].to_bits(),
        clear_f32[3].to_bits(),
    ];

    let cs_buf_src = r#"
RWByteAddressBuffer g_out : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 64u && idx < 128u) {
        g_out.Store(idx * 4u, 0xAABB0000u | idx);
    }
}
"#;
    let cs_tex_src = r#"
RWTexture2D<float4> g_tex : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint x = dtid.x;
    uint y = dtid.y;
    if (x >= 8u && x < 24u && y >= 8u && y < 24u) {
        g_tex[uint2(x, y)] = float4(1.0, 0.0, 0.25, 1.0);
    }
}
"#;

    let (cs_buf_spv, cs_buf_b) =
        compile_hlsl_opt("e634_cs_buf.hlsl", cs_buf_src, "main", "cs_5_0", 0);
    let (cs_tex_spv, cs_tex_b) =
        compile_hlsl_opt("e634_cs_tex.hlsl", cs_tex_src, "main", "cs_5_0", 0);
    let buf_slot = find_binding(&cs_buf_b, 4, 0);
    let tex_slot = find_binding(&cs_tex_b, 10, 0);

    let resources = vec![
        make_buffer_spec(BUF_ID, BUF_BYTES, false, false),
        make_buffer_spec(BUF_RB_ID, BUF_BYTES, false, true),
        make_tex2d_spec(TEX8_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(TEX8_RB_ID, rb8_bytes, false, true),
        make_tex2d_spec(
            TEX16F_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(TEX16F_RB_ID, rb16f_bytes, false, true),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_BUF,
            cs_spirv: cs_buf_spv,
            bindings: cs_buf_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_TEX8,
            cs_spirv: cs_tex_spv.clone(),
            bindings: cs_tex_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_TEX16F,
            cs_spirv: cs_tex_spv,
            bindings: cs_tex_b,
        },
    ];

    let cmds = vec![
        // Clear RWByteAddressBuffer to 0x11223344.
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_ID,
            dst_offset: 0,
            num_bytes: BUF_BYTES,
            pattern: CLEAR_UINT.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: BUF_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        // Clear RGBA8_UNORM and RGBA16F RWTexture2D targets to [0.25, 0.5, 0.75, 1.0].
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: TEX8_ID,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_bits,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: TEX16F_ID,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_bits,
            dst_box: None,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: TEX8_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: TEX16F_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        // Dispatch subset writers.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BUF,
            bindings: vec![uav_buf_binding(buf_slot, BUF_ID, BUF_BYTES)],
            x: 8,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_TEX8,
            bindings: vec![uav_image_binding(tex_slot, TEX8_ID)],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_TEX16F,
            bindings: vec![uav_image_binding(tex_slot, TEX16F_ID)],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // Read back buffer and both textures.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: BUF_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: TEX8_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: TEX16F_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_ID,
            dst_offset: 0,
            src_id: BUF_ID,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: TEX8_RB_ID,
            dst_offset: 0,
            row_pitch: pitch8,
            width: W,
            height: H,
            src_tex_id: TEX8_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: TEX16F_RB_ID,
            dst_offset: 0,
            row_pitch: pitch16f,
            width: W,
            height: H,
            src_tex_id: TEX16F_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB_ID, BUF_BYTES as usize),
                (TEX8_RB_ID, rb8_bytes as usize),
                (TEX16F_RB_ID, rb16f_bytes as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute clear_uav batch");

    assert_eq!(batch.compute_dispatches, 3);

    // 1. Verify RWByteAddressBuffer clear + subset overwrite.
    let buf_rb = find_rb(&batch.readback_buffers, BUF_RB_ID);
    for i in 0..BUF_ELEMS {
        let off = (i * 4) as usize;
        let got = u32::from_le_bytes([
            buf_rb[off],
            buf_rb[off + 1],
            buf_rb[off + 2],
            buf_rb[off + 3],
        ]);
        let expected = if (64..128).contains(&i) {
            0xAABB_0000 | i
        } else {
            CLEAR_UINT
        };
        assert_eq!(
            got, expected,
            "{adapter_name}: RWByteAddressBuffer elem[{i}] mismatch: got=0x{got:08x} expected=0x{expected:08x}"
        );
    }

    // 2. Verify RGBA8_UNORM RWTexture2D clear + subset overwrite.
    let rb8 = find_rb(&batch.readback_buffers, TEX8_RB_ID);
    for y in 0..H {
        for x in 0..W {
            let got = sample_rgba(rb8, pitch8, x, y);
            let expected = if (8..24).contains(&x) && (8..24).contains(&y) {
                [255, 0, 64, 255]
            } else {
                [64, 128, 191, 255]
            };
            assert_rgba_near(
                got,
                expected,
                1,
                &format!("{adapter_name} RGBA8_UNORM ({x},{y})"),
            );
        }
    }

    // 3. Verify RGBA16F RWTexture2D clear + subset overwrite.
    let rb16f = find_rb(&batch.readback_buffers, TEX16F_RB_ID);
    for y in 0..H {
        for x in 0..W {
            let got = sample_rgba16f(rb16f, pitch16f, x, y);
            let expected = if (8..24).contains(&x) && (8..24).contains(&y) {
                [1.0f32, 0.0, 0.25, 1.0]
            } else {
                clear_f32
            };
            for c in 0..4 {
                let diff = (got[c] - expected[c]).abs();
                assert!(
                    diff <= 0.002,
                    "{adapter_name} RGBA16F ({x},{y}) ch{c} mismatch: got={got:?} expected={expected:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry634] {adapter_name} clear_uav PASS: buf={BUF_ELEMS} u32s, tex8={W}x{H}, tex16f={W}x{H}"
    );
    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_ID,
            BUF_RB_ID,
            TEX8_ID,
            TEX8_RB_ID,
            TEX16F_ID,
            TEX16F_RB_ID,
        ],
        "clear_uav",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry634_msaa4x_sample_mask_and_alpha_to_coverage_resolve() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("msaa4x_mask_a2c") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const MSAA_ID: u64 = 634_201;
    const RESOLVE_ID: u64 = 634_202;
    const RB_ID: u64 = 634_203;
    const PSO_SAMPLE_MASK: u64 = 634_250;
    const PSO_ALPHA_TO_COV: u64 = 634_251;

    let vs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;
    let ps_white_src = r#"
float4 main() : SV_Target0 {
    return float4(1.0, 1.0, 1.0, 1.0);
}
"#;
    let ps_half_alpha_src = r#"
float4 main() : SV_Target0 {
    return float4(1.0, 1.0, 1.0, 0.5);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e634_fs_vs.hlsl", vs_src, "main", "vs_5_0", 0);
    let (ps_w_spv, ps_w_b) = compile_hlsl_opt(
        "e634_ps_white.hlsl",
        ps_white_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_a_spv, ps_a_b) = compile_hlsl_opt(
        "e634_ps_half_a.hlsl",
        ps_half_alpha_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut b_mask = vs_b.clone();
    b_mask.extend(ps_w_b);
    let pso_mask = make_gfx_pso(
        PSO_SAMPLE_MASK,
        vs_spv.clone(),
        Some(ps_w_spv),
        b_mask,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        4,
    );

    let mut b_a2c = vs_b;
    b_a2c.extend(ps_a_b);
    let pso_a2c = make_gfx_pso(
        PSO_ALPHA_TO_COV,
        vs_spv,
        Some(ps_a_spv),
        b_a2c,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        4,
    )
    .with_alpha_to_coverage(true);

    // Enable 2 of 4 samples (bits 0 and 2 = 0x5) on the left-half PSO.
    exec.set_graphics_pso_ext(
        PSO_SAMPLE_MASK,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0x5),
    );

    let resources = vec![
        D3d12ExecResourceSpec {
            id: MSAA_ID,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        make_tex2d_spec(RESOLVE_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MSAA_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: MSAA_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(MSAA_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Left half: SampleMask = 0x5 (2/4 samples -> ~128).
        D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE_MASK,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Right half: AlphaToCoverageEnable = true, alpha = 0.5 (~2/4 samples -> ~128).
        D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ALPHA_TO_COV,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MSAA_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RESOLVE_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_RESOLVE_DEST,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RESOLVE_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: MSAA_ID,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RESOLVE_ID,
            before: D3D12_RESOURCE_STATE_RESOLVE_DEST,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RESOLVE_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_mask, pso_a2c],
            &[],
            &cmds,
            None,
        )
        .expect("execute msaa4x_mask_a2c batch");
    assert_eq!(batch.draw_calls, 2);

    let rb = find_rb(&batch.readback_buffers, RB_ID);
    let left_px = sample_rgba(rb, pitch, 16, 32);
    let right_px = sample_rgba(rb, pitch, 48, 32);
    eprintln!(
        "[entry634] {adapter_name} msaa4x: left(sample_mask=0x5)={left_px:?} right(a2c alpha=0.5)={right_px:?}"
    );

    assert_rgba_near(
        left_px,
        [128, 128, 128, 255],
        2,
        &format!("{adapter_name} SampleMask=0x5"),
    );
    // Alpha-to-coverage at 0.5 on 4x MSAA covers 2 of 4 samples (~128/255) on both adapters.
    for c in 0..3 {
        assert!(
            right_px[c].abs_diff(128) <= 4,
            "{adapter_name} AlphaToCoverage(0.5) ch{c} mismatch: got={right_px:?} expected~[128,128,128,255]"
        );
    }

    cleanup_and_check_leaks(&mut exec, &[MSAA_ID, RESOLVE_ID, RB_ID], "msaa4x_mask_a2c");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry634_continuous_16frame_ring_soak() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("ring_soak_16") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const NUM_FRAMES: u32 = 16;
    let pitch = aligned_pitch(W * 4);
    let rb_tex_bytes = u64::from(pitch) * u64::from(H);
    const CBV_BYTES: u64 = 256;
    const MARKER_BYTES: u64 = 64;

    const CBV_ID: u64 = 634_301;
    const MARKER_ID: u64 = 634_302;
    const MARKER_RB_ID: u64 = 634_303;
    const RT_ID: u64 = 634_304;
    const RT_RB_ID: u64 = 634_305;
    const PSO_CS: u64 = 634_350;
    const PSO_GFX: u64 = 634_351;

    let cs_src = r#"
cbuffer FrameCB : register(b0) {
    float4 g_color;
    uint4 g_meta;
};
RWByteAddressBuffer g_marker : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint f = g_meta.x;
    g_marker.Store(0u, f);
    g_marker.Store(4u, 0xCAFE0000u | f);
}
"#;
    let vs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;
    let ps_src = r#"
cbuffer FrameCB : register(b0) {
    float4 g_color;
    uint4 g_meta;
};
float4 main() : SV_Target0 {
    return float4(g_color.rgb, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e634_soak_cs.hlsl", cs_src, "main", "cs_5_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e634_soak_vs.hlsl", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e634_soak_ps.hlsl",
        ps_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cbv_slot = find_binding(&cs_b, 0, 0);
    let cs_uav_slot = find_binding(&cs_b, 4, 0);
    let ps_cbv_slot = find_binding(&ps_b, 0, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let mut gfx_b = vs_b;
    gfx_b.extend(ps_b);
    let gfx_pso = make_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        gfx_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
    );

    let resources = vec![
        make_buffer_spec(CBV_ID, CBV_BYTES, true, false),
        make_buffer_spec(MARKER_ID, MARKER_BYTES, false, false),
        make_buffer_spec(MARKER_RB_ID, MARKER_BYTES, false, true),
        make_tex2d_spec(RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RT_RB_ID, rb_tex_bytes, false, true),
    ];

    let mut baseline_tracked_bytes: Option<u64> = None;

    for frame in 0..NUM_FRAMES {
        let r = (frame + 1) as f32 / NUM_FRAMES as f32;
        let g = (NUM_FRAMES - frame) as f32 / NUM_FRAMES as f32;
        let b = ((frame * 37) & 255) as f32 / 255.0;

        let mut cbv_data = [0u8; CBV_BYTES as usize];
        cbv_data[0..4].copy_from_slice(&r.to_le_bytes());
        cbv_data[4..8].copy_from_slice(&g.to_le_bytes());
        cbv_data[8..12].copy_from_slice(&b.to_le_bytes());
        cbv_data[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        cbv_data[16..20].copy_from_slice(&frame.to_le_bytes());

        let cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: vec![
                    cbv_binding(cs_cbv_slot, SHADER_STAGE_COMPUTE_BIT, CBV_ID, CBV_BYTES),
                    uav_buf_binding(cs_uav_slot, MARKER_ID, MARKER_BYTES),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: MARKER_ID,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: if frame == 0 {
                    0
                } else {
                    D3D12_RESOURCE_STATE_COPY_SOURCE
                },
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_GFX,
                bindings: vec![cbv_binding(
                    ps_cbv_slot,
                    SHADER_STAGE_PIXEL_BIT,
                    CBV_ID,
                    CBV_BYTES,
                )],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: MARKER_RB_ID,
                dst_offset: 0,
                src_id: MARKER_ID,
                src_offset: 0,
                num_bytes: MARKER_BYTES,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RT_RB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(CBV_ID, &cbv_data)],
                &[
                    (MARKER_RB_ID, MARKER_BYTES as usize),
                    (RT_RB_ID, rb_tex_bytes as usize),
                ],
                std::slice::from_ref(&gfx_pso),
                std::slice::from_ref(&cmp_pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("ring soak frame {frame} failed: {e:?}"));
        exec.wait_all_pending_submissions()
            .expect("wait_all_pending_submissions");
        exec.retire_completed();

        assert_eq!(batch.compute_dispatches, 1);
        assert_eq!(batch.draw_calls, 1);

        let mrb = find_rb(&batch.readback_buffers, MARKER_RB_ID);
        let got_f = u32::from_le_bytes([mrb[0], mrb[1], mrb[2], mrb[3]]);
        let got_tag = u32::from_le_bytes([mrb[4], mrb[5], mrb[6], mrb[7]]);
        assert_eq!(
            got_f, frame,
            "{adapter_name} frame {frame}: marker index mismatch"
        );
        assert_eq!(
            got_tag,
            0xCAFE_0000 | frame,
            "{adapter_name} frame {frame}: marker tag mismatch"
        );

        let trb = find_rb(&batch.readback_buffers, RT_RB_ID);
        let px = sample_rgba(trb, pitch, 16, 16);
        let exp = [
            (r * 255.0).round() as u8,
            (g * 255.0).round() as u8,
            (b * 255.0).round() as u8,
            255u8,
        ];
        assert_rgba_near(
            px,
            exp,
            2,
            &format!("{adapter_name} frame {frame} color ramp"),
        );

        let tracked = exec.tracked_allocated_bytes();
        if let Some(base) = baseline_tracked_bytes {
            assert_eq!(
                tracked, base,
                "{adapter_name} frame {frame}: tracked memory drifted from {base} to {tracked}"
            );
        } else {
            baseline_tracked_bytes = Some(tracked);
        }
    }

    eprintln!(
        "[entry634] {adapter_name} ring_soak_16 PASS: {NUM_FRAMES} frames verified, steady_tracked_bytes={}",
        baseline_tracked_bytes.unwrap_or(0)
    );
    cleanup_and_check_leaks(
        &mut exec,
        &[CBV_ID, MARKER_ID, MARKER_RB_ID, RT_ID, RT_RB_ID],
        "ring_soak_16",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
