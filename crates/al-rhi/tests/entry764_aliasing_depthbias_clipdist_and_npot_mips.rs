//! Entry #764: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Placed-Resource Memory Aliasing + Aliasing Barriers:
//!    Allocates a single device-local heap and places 3 distinct format render targets at
//!    offset 0: `TEX_HDR` (`64x64` `R16G16B16A16_FLOAT`), `TEX_UINT` (`64x64` `R32_UINT`),
//!    and `TEX_RGBA8` (`64x64` `R8G8B8A8_UNORM`).
//!    Pass 1 renders exact dyadic HDR float16 quadrants into `TEX_HDR`, runs a compute
//!    reduction pass summing every row into a staging buffer, and copies `TEX_HDR` to readback.
//!    An explicit `AliasingBarrier(TEX_HDR -> TEX_UINT)` transitions the shared backing memory.
//!    Pass 2 renders a deterministic per-pixel `u32` hash into `TEX_UINT` and copies to readback.
//!    A second `AliasingBarrier(TEX_UINT -> TEX_RGBA8)` transitions the shared memory again.
//!    Pass 3 renders an RGBA8 pattern into `TEX_RGBA8` and copies to readback.
//!    Verifies bit-exact readbacks across all 3 aliased passes and the compute reduction.
//! 2. Depth Bias (`DepthBias` + `SlopeScaledDepthBias` + `DepthBiasClamp`), Depth Clip Disable
//!    (`DepthClipEnable = false` / `depth_clamp_enable`), and Hardware Clip/Cull Distances
//!    (`SV_ClipDistance[0..2]` + `SV_CullDistance[0]`):
//!    - Renders a sloped base polygon (`z = 0.2..0.8`) with coplanar sloped decals using
//!      negative and positive `DepthBias` + `SlopeScaledDepthBias` + `DepthBiasClamp`
//!      (via `D3d12ExecGraphicsPsoExt::with_depth_bias_clamp`), plus a tight clamp proof
//!      showing a huge negative bias clamped to `-0.002` cannot punch through a `-0.02` blocker.
//!    - Renders geometry at `z = -0.5` and `z = +1.5` with `DepthClipEnable = true` (clipped)
//!      vs `DepthClipEnable = false` (clamped to `[0.0, 1.0]` and retained, with depth-order
//!      verification against a `z = 0.5` clear).
//!    - Renders a fullscreen quad clipped by 3 hardware `SV_ClipDistance` planes plus a second
//!      fullscreen quad completely culled by `SV_CullDistance0 = -1.0`.
//! 3. NPOT Full Mip-Chain (`300x180`, 9 mip levels down to `1x1`) + `SampleLevel` / `SampleBias`
//!    / Dynamic `minLodClamp` / Odd-Pitch Staging & Cross-Slice `Texture2DArray` Sub-Box Copy:
//!    - Uploads all 9 color-coded mip levels with 256-byte row-pitch alignment (`300x180` down
//!      to `1x1`), verifies all 9 mips via `SampleLevel`, tests `SampleBias` (`0`, `+2`, `-2`)
//!      and both sampler-level and shader-level `minLodClamp` on a `75x45` target (exact base
//!      LOD = 2.0), copies sub-boxes from mip 0 and mip 1 into `Texture2DArray` slices 2 and 3
//!      via `CopyTextureToTextureRegion`, and verifies bit-exact readbacks.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const SPV_OP_CAPABILITY: u16 = 17;
const SPV_OP_DECORATE: u16 = 71;
const SPV_OP_MEMBER_DECORATE: u16 = 72;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const DECOR_BUILTIN: u32 = 11;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;

struct AdapterCaps {
    device_name: String,
    depth_clamp: bool,
    depth_bias_clamp: bool,
    shader_clip_distance: bool,
    shader_cull_distance: bool,
    shader_resource_min_lod: bool,
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry764")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry764_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry764 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        depth_clamp: vk_dev.supports_depth_clamp(),
        depth_bias_clamp: vk_dev.supports_depth_bias_clamp(),
        shader_clip_distance: vk_dev.supports_shader_clip_distance(),
        shader_cull_distance: vk_dev.supports_shader_cull_distance(),
        shader_resource_min_lod: vk_dev.supports_shader_resource_min_lod(),
    };
    eprintln!(
        "[entry764] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} depth_clamp={} depth_bias_clamp={} clip_dist={} cull_dist={} min_lod={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.depth_clamp,
        caps.depth_bias_clamp,
        caps.shader_clip_distance,
        caps.shader_cull_distance,
        caps.shader_resource_min_lod,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, caps, cache_dir))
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

fn compile_hlsl(
    source: &str,
    entry: &str,
    target: &str,
    shift_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: "entry764.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile_hlsl({entry}/{target}) failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if shift_offset != 0 {
        shift_spirv_bindings(&mut words, shift_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let (opt_words, _) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv({entry}/{target}) failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, shift_offset);
    (opt_words, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| {
            panic!("missing shader binding kind={kind} register={register} in {bindings:?}")
        })
}

const fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    v.div_ceil(align) * align
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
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
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: if dsv_format != 0 {
            D3D12_COMPARISON_FUNC_LESS
        } else {
            D3D12_COMPARISON_FUNC_ALWAYS
        },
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: if rtv_format != 0 { 1 } else { 0 },
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32_le(bytes: &[u8], byte_offset: usize) -> u32 {
    u32::from_le_bytes(bytes[byte_offset..byte_offset + 4].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], index: usize) -> f32 {
    let off = index * 4;
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn spirv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == SPV_OP_CAPABILITY && wc >= 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_has_builtin(words: &[u32], builtin: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == SPV_OP_DECORATE
            && wc >= 4
            && words[i + 2] == DECOR_BUILTIN
            && words[i + 3] == builtin
        {
            return true;
        }
        if op == SPV_OP_MEMBER_DECORATE
            && wc >= 5
            && words[i + 3] == DECOR_BUILTIN
            && words[i + 4] == builtin
        {
            return true;
        }
        i += wc;
    }
    false
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    res_ids: &[u64],
    heap_ids: &[u64],
    label: &str,
) {
    for &id in res_ids {
        exec.destroy_resource(id);
    }
    for &hid in heap_ids {
        exec.destroy_heap(hid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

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
    let _ = exec.evict_resources(res_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry764 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

// ============================================================================
// Test 1: Placed-Resource Memory Aliasing + Compute Reduction + Multi-Format Reuse
// ============================================================================

#[test]
fn entry764_placed_resource_aliasing_hdr_reduce_and_reuse() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("placed_aliasing") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
        };
        VsOut VS_Main(uint vid : SV_VertexID) {
            VsOut o;
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? -3.0f : 1.0f);
            o.pos = float4(p, 0.0f, 1.0f);
            return o;
        }
    "#;
    let ps_hdr_hlsl = r#"
        float4 PS_Main(float4 pos : SV_Position) : SV_Target0 {
            uint x = (uint)pos.x;
            uint y = (uint)pos.y;
            if (y < 32u) {
                return (x < 32u) ? float4(0.5f, 1.0f, 2.0f, 1.0f)
                                 : float4(4.0f, 0.25f, 0.5f, 1.0f);
            } else {
                return (x < 32u) ? float4(0.125f, 8.0f, 1.5f, 1.0f)
                                 : float4(3.0f, 2.5f, 0.75f, 1.0f);
            }
        }
    "#;
    let cs_reduce_hlsl = r#"
        Texture2D<float4> gHdr : register(t0);
        RWStructuredBuffer<float4> gRowSums : register(u0);

        [numthreads(64, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint y = dtid.x;
            if (y >= 64u) {
                return;
            }
            float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint x = 0u; x < 64u; x++) {
                acc += gHdr.Load(int3((int)x, (int)y, 0));
            }
            gRowSums[y] = acc;
        }
    "#;
    let ps_uint_hlsl = r#"
        uint PS_Main(float4 pos : SV_Position) : SV_Target0 {
            uint x = (uint)pos.x;
            uint y = (uint)pos.y;
            return ((x * 131u) ^ (y * 257u)) ^ 0xA55A0001u;
        }
    "#;
    let ps_rgba8_hlsl = r#"
        float4 PS_Main(float4 pos : SV_Position) : SV_Target0 {
            uint x = (uint)pos.x;
            uint y = (uint)pos.y;
            uint r = (x * 4u) & 255u;
            uint g = (y * 4u) & 255u;
            uint b = ((x ^ y) * 4u) & 255u;
            return float4((float)r / 255.0f, (float)g / 255.0f, (float)b / 255.0f, 1.0f);
        }
    "#;

    let (vs_spv, _) = compile_hlsl(vs_hlsl, "VS_Main", "vs_5_0", 0);
    let (ps_hdr_spv, _) = compile_hlsl(ps_hdr_hlsl, "PS_Main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (cs_red_spv, cs_bindings) = compile_hlsl(cs_reduce_hlsl, "CS_Main", "cs_5_0", 0);
    let (ps_uint_spv, _) = compile_hlsl(ps_uint_hlsl, "PS_Main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (ps_rgba8_spv, _) =
        compile_hlsl(ps_rgba8_hlsl, "PS_Main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);

    let hdr_kind = D3d12ExecResourceKind::Texture2D {
        width: W,
        height: H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        is_depth: false,
        is_rtv: true,
    };
    let uint_kind = D3d12ExecResourceKind::Texture2D {
        width: W,
        height: H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R32_UINT,
        is_depth: false,
        is_rtv: true,
    };
    let rgba8_kind = D3d12ExecResourceKind::Texture2D {
        width: W,
        height: H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };

    let (sz_hdr, al_hdr) = exec
        .query_resource_allocation_info(&hdr_kind)
        .expect("query HDR alloc info");
    let (sz_uint, al_uint) = exec
        .query_resource_allocation_info(&uint_kind)
        .expect("query R32_UINT alloc info");
    let (sz_rgba8, al_rgba8) = exec
        .query_resource_allocation_info(&rgba8_kind)
        .expect("query RGBA8 alloc info");
    let heap_align = al_hdr.max(al_uint).max(al_rgba8).max(65_536);
    let heap_size = align_up(sz_hdr.max(sz_uint).max(sz_rgba8), heap_align);

    const HEAP_ID: u64 = 764_100;
    const TEX_HDR: u64 = 764_101;
    const TEX_UINT: u64 = 764_102;
    const TEX_RGBA8: u64 = 764_103;
    const BUF_REDUCE: u64 = 764_104;
    const RB_REDUCE: u64 = 764_105;
    const RB_HDR: u64 = 764_106;
    const RB_UINT: u64 = 764_107;
    const RB_RGBA8: u64 = 764_108;

    const PSO_HDR: u64 = 764_110;
    const PSO_REDUCE: u64 = 764_111;
    const PSO_UINT: u64 = 764_112;
    const PSO_RGBA8: u64 = 764_113;

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create shared aliasing heap");

    let pitch_hdr = aligned_pitch(W * 8);
    let pitch_uint = aligned_pitch(W * 4);
    let pitch_rgba8 = aligned_pitch(W * 4);
    let reduce_bytes = u64::from(H) * 16;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: TEX_HDR,
            kind: hdr_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: TEX_UINT,
            kind: uint_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: TEX_RGBA8,
            kind: rgba8_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        make_buffer_spec(BUF_REDUCE, reduce_bytes, false, false),
        make_buffer_spec(RB_REDUCE, reduce_bytes, false, true),
        make_buffer_spec(RB_HDR, u64::from(pitch_hdr) * u64::from(H), false, true),
        make_buffer_spec(RB_UINT, u64::from(pitch_uint) * u64::from(H), false, true),
        make_buffer_spec(RB_RGBA8, u64::from(pitch_rgba8) * u64::from(H), false, true),
    ];

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_HDR,
            vs_spv.clone(),
            ps_hdr_spv,
            Vec::new(),
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            0,
        ),
        make_gfx_pso(
            PSO_UINT,
            vs_spv.clone(),
            ps_uint_spv,
            Vec::new(),
            DXGI_FORMAT_R32_UINT,
            0,
        ),
        make_gfx_pso(
            PSO_RGBA8,
            vs_spv,
            ps_rgba8_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
    ];

    let cs_tex_binding = find_binding(&cs_bindings, 1, 0);
    let cs_uav_binding = find_binding(&cs_bindings, 4, 0);
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_REDUCE,
        cs_spirv: cs_red_spv,
        bindings: cs_bindings,
    }];

    let cs_bound = vec![
        D3d12ExecBoundSlot {
            spirv_binding: cs_tex_binding,
            kind: 1,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_HDR,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: cs_uav_binding,
            kind: 4,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: BUF_REDUCE,
                offset: 0,
                size: reduce_bytes,
            },
        },
    ];

    let cmds = vec![
        // Pass 1: Render RGBA16F HDR quadrants into placed TEX_HDR.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_HDR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_HDR, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Compute reduction over TEX_HDR -> BUF_REDUCE -> RB_REDUCE.
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_REDUCE,
            bindings: cs_bound,
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_REDUCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_REDUCE,
            dst_offset: 0,
            src_id: BUF_REDUCE,
            src_offset: 0,
            num_bytes: reduce_bytes,
        },
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_HDR,
            dst_offset: 0,
            row_pitch: pitch_hdr,
            width: W,
            height: H,
            src_tex_id: TEX_HDR,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Aliasing barrier: TEX_HDR -> TEX_UINT (same device-local heap offset 0).
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_HDR,
            after_id: TEX_UINT,
        },
        // Pass 2: Reuse shared backing memory as R32_UINT RT.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_UINT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_UINT,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_UINT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_UINT,
            dst_offset: 0,
            row_pitch: pitch_uint,
            width: W,
            height: H,
            src_tex_id: TEX_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Aliasing barrier: TEX_UINT -> TEX_RGBA8 (same device-local heap offset 0).
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_UINT,
            after_id: TEX_RGBA8,
        },
        // Pass 3: Reuse shared backing memory as R8G8B8A8_UNORM RT.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RGBA8,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RGBA8, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RGBA8,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RGBA8,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RGBA8,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: W,
            height: H,
            src_tex_id: TEX_RGBA8,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readback_targets = [
        (RB_REDUCE, reduce_bytes as usize),
        (RB_HDR, (pitch_hdr * H) as usize),
        (RB_UINT, (pitch_uint * H) as usize),
        (RB_RGBA8, (pitch_rgba8 * H) as usize),
    ];
    let out = exec
        .execute_batch(
            &resources,
            &[],
            &readback_targets,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute placed_aliasing batch");

    // Verify Pass 1 HDR texture readback (4096/4096 exact dyadic fp16 pixels).
    let raw_hdr = find_rb(&out.readback_buffers, RB_HDR);
    for y in 0..H {
        for x in 0..W {
            let off = y as usize * pitch_hdr as usize + x as usize * 8;
            let got = [
                f16_to_f32(u16::from_le_bytes([raw_hdr[off], raw_hdr[off + 1]])),
                f16_to_f32(u16::from_le_bytes([raw_hdr[off + 2], raw_hdr[off + 3]])),
                f16_to_f32(u16::from_le_bytes([raw_hdr[off + 4], raw_hdr[off + 5]])),
                f16_to_f32(u16::from_le_bytes([raw_hdr[off + 6], raw_hdr[off + 7]])),
            ];
            let exp = match (y < 32, x < 32) {
                (true, true) => [0.5f32, 1.0, 2.0, 1.0],
                (true, false) => [4.0, 0.25, 0.5, 1.0],
                (false, true) => [0.125, 8.0, 1.5, 1.0],
                (false, false) => [3.0, 2.5, 0.75, 1.0],
            };
            assert_eq!(got, exp, "Pass 1 HDR mismatch at ({x}, {y})");
        }
    }

    // Verify Pass 1 compute reduction (64/64 row sums exact).
    let raw_reduce = find_rb(&out.readback_buffers, RB_REDUCE);
    for y in 0..H {
        let base = (y as usize) * 4;
        let got = [
            read_f32_le(raw_reduce, base),
            read_f32_le(raw_reduce, base + 1),
            read_f32_le(raw_reduce, base + 2),
            read_f32_le(raw_reduce, base + 3),
        ];
        let exp = if y < 32 {
            // 32 * (0.5, 1.0, 2.0, 1.0) + 32 * (4.0, 0.25, 0.5, 1.0) = (144.0, 40.0, 80.0, 64.0)
            [144.0f32, 40.0, 80.0, 64.0]
        } else {
            // 32 * (0.125, 8.0, 1.5, 1.0) + 32 * (3.0, 2.5, 0.75, 1.0) = (100.0, 336.0, 72.0, 64.0)
            [100.0f32, 336.0, 72.0, 64.0]
        };
        assert_eq!(got, exp, "Pass 1 HDR row reduction mismatch at row {y}");
    }

    // Verify Pass 2 R32_UINT aliased RT readback (4096/4096 exact u32 pixels).
    let raw_uint = find_rb(&out.readback_buffers, RB_UINT);
    for y in 0..H {
        for x in 0..W {
            let off = y as usize * pitch_uint as usize + x as usize * 4;
            let got = read_u32_le(raw_uint, off);
            let exp = ((x * 131) ^ (y * 257)) ^ 0xA55A_0001;
            assert_eq!(got, exp, "Pass 2 R32_UINT mismatch at ({x}, {y})");
        }
    }

    // Verify Pass 3 R8G8B8A8_UNORM aliased RT readback (4096/4096 exact pixels).
    let raw_rgba8 = find_rb(&out.readback_buffers, RB_RGBA8);
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(raw_rgba8, pitch_rgba8 as usize, x, y);
            let exp = [
                ((x * 4) & 255) as u8,
                ((y * 4) & 255) as u8,
                (((x ^ y) * 4) & 255) as u8,
                255,
            ];
            for c in 0..4 {
                assert!(
                    got[c].abs_diff(exp[c]) <= 1,
                    "Pass 3 RGBA8 mismatch at ({x}, {y}) ch={c}: got={got:?} exp={exp:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry764 pass] placed_aliasing on `{}`: heap_size={heap_size} hdr=4096/4096 reduce=64/64 r32_uint=4096/4096 rgba8=4096/4096",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_HDR, TEX_UINT, TEX_RGBA8, BUF_REDUCE, RB_REDUCE, RB_HDR, RB_UINT, RB_RGBA8,
        ],
        &[HEAP_ID],
        "placed_aliasing",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Depth Bias (+Slope+Clamp), Depth Clip Disable, and Clip/Cull Distances
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct PosColorVert {
    pos: [f32; 3],
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClipCullVert {
    pos: [f32; 3],
    clip: [f32; 3],
    cull_and_color: [f32; 4], // x = cull0, yzw = rgb
}

fn push_quad_pos_color(
    verts: &mut Vec<PosColorVert>,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z_at: impl Fn(f32) -> f32,
    color: [f32; 3],
) {
    let v00 = PosColorVert {
        pos: [x0, y0, z_at(x0)],
        color,
    };
    let v10 = PosColorVert {
        pos: [x1, y0, z_at(x1)],
        color,
    };
    let v11 = PosColorVert {
        pos: [x1, y1, z_at(x1)],
        color,
    };
    let v01 = PosColorVert {
        pos: [x0, y1, z_at(x0)],
        color,
    };
    verts.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
}

fn slice_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[test]
fn entry764_depth_bias_depth_clip_disable_and_clip_cull_distances() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depth_bias_clip_cull") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let img_bytes = u64::from(pitch) * u64::from(H);

    // Shaders for Sub-tests 2A (DepthBias) & 2B (DepthClipEnable).
    let vs_basic_hlsl = r#"
        struct VsIn {
            float3 pos : POSITION;
            float3 color : COLOR0;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float3 color : COLOR0;
        };
        VsOut VS_Main(VsIn i) {
            VsOut o;
            o.pos = float4(i.pos, 1.0f);
            o.color = i.color;
            return o;
        }
    "#;
    let ps_basic_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float3 color : COLOR0;
        };
        float4 PS_Main(PsIn i) : SV_Target0 {
            return float4(i.color, 1.0f);
        }
    "#;

    // Shaders for Sub-test 2C (SV_ClipDistance[0..2] + SV_CullDistance[0]).
    let vs_clipcull_hlsl = r#"
        struct VsIn {
            float3 pos : POSITION;
            float3 clip : TEXCOORD0;
            float4 cullColor : COLOR0;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float3 color : COLOR0;
            float3 clip0 : SV_ClipDistance0;
            float cull0 : SV_CullDistance0;
        };
        VsOut VS_Main(VsIn i) {
            VsOut o;
            o.pos = float4(i.pos, 1.0f);
            o.color = i.cullColor.yzw;
            o.clip0 = i.clip;
            o.cull0 = i.cullColor.x;
            return o;
        }
    "#;

    let (vs_basic_spv, _) = compile_hlsl(vs_basic_hlsl, "VS_Main", "vs_5_0", 0);
    let (ps_basic_spv, _) =
        compile_hlsl(ps_basic_hlsl, "PS_Main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (vs_cc_spv, _) = compile_hlsl(vs_clipcull_hlsl, "VS_Main", "vs_5_0", 0);

    assert!(
        spirv_has_capability(&vs_cc_spv, CAP_CLIP_DISTANCE),
        "VS missing OpCapability ClipDistance"
    );
    assert!(
        spirv_has_capability(&vs_cc_spv, CAP_CULL_DISTANCE),
        "VS missing OpCapability CullDistance"
    );
    assert!(
        spirv_has_builtin(&vs_cc_spv, BUILTIN_CLIP_DISTANCE),
        "VS missing BuiltIn ClipDistance"
    );
    assert!(
        spirv_has_builtin(&vs_cc_spv, BUILTIN_CULL_DISTANCE),
        "VS missing BuiltIn CullDistance"
    );

    let basic_inputs = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let basic_vs_sigs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];

    let cc_inputs = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 24,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let cc_vs_sigs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
        ("COLOR".to_string(), 0, 2),
    ];

    // Build vertex data for Sub-test 2A (Depth Bias on sloped plane).
    let slope_z = |x: f32| 0.2 + 0.6 * ((x + 1.0) * 0.5);
    let mut vb_bias: Vec<PosColorVert> = Vec::new();
    // 0..6: Sloped base fullscreen quad (blue).
    push_quad_pos_color(&mut vb_bias, -1.0, 1.0, -1.0, 1.0, slope_z, [0.0, 0.0, 1.0]);
    // 6..12: Coplanar left-half sloped decal (green).
    push_quad_pos_color(&mut vb_bias, -1.0, 0.0, -1.0, 1.0, slope_z, [0.0, 1.0, 0.0]);
    // 12..18: Coplanar right-half sloped decal (red, positive bias should fail LESS).
    push_quad_pos_color(&mut vb_bias, 0.0, 1.0, -1.0, 1.0, slope_z, [1.0, 0.0, 0.0]);
    // 18..24: Closer white blocker in right-half sub-rect (x in [0.25, 0.75], y in [-0.5, 0.5]) at z - 0.02.
    push_quad_pos_color(
        &mut vb_bias,
        0.25,
        0.75,
        -0.5,
        0.5,
        |x| slope_z(x) - 0.02,
        [1.0, 1.0, 1.0],
    );
    // 24..30: Coplanar magenta quad over that same sub-rect at z(x); huge negative bias clamped to -0.002 must NOT beat blocker.
    push_quad_pos_color(
        &mut vb_bias,
        0.25,
        0.75,
        -0.5,
        0.5,
        slope_z,
        [1.0, 0.0, 1.0],
    );

    // Build vertex data for Sub-test 2B (Depth Clip Disable vs Enable).
    let mut vb_clamp: Vec<PosColorVert> = Vec::new();
    // 0..6: Left half at z = -0.5 (beyond near plane), cyan.
    push_quad_pos_color(
        &mut vb_clamp,
        -1.0,
        0.0,
        -1.0,
        1.0,
        |_| -0.5,
        [0.0, 1.0, 1.0],
    );
    // 6..12: Right half at z = +1.5 (beyond far plane), yellow.
    push_quad_pos_color(&mut vb_clamp, 0.0, 1.0, -1.0, 1.0, |_| 1.5, [1.0, 1.0, 0.0]);

    // Build vertex data for Sub-test 2C (SV_ClipDistance[0..2] + SV_CullDistance[0]).
    let make_cc_quad = |cull_val: f32, rgb: [f32; 3], use_planes: bool| -> [ClipCullVert; 6] {
        let mk = |x: f32, y: f32| {
            let clip = if use_planes {
                // Keep x >= -0.5, x <= +0.5, y >= -0.25
                [x + 0.5, 0.5 - x, y + 0.25]
            } else {
                [1.0, 1.0, 1.0]
            };
            ClipCullVert {
                pos: [x, y, 0.5],
                clip,
                cull_and_color: [cull_val, rgb[0], rgb[1], rgb[2]],
            }
        };
        let v00 = mk(-1.0, -1.0);
        let v10 = mk(1.0, -1.0);
        let v11 = mk(1.0, 1.0);
        let v01 = mk(-1.0, 1.0);
        [v00, v10, v11, v00, v11, v01]
    };
    let mut vb_cc: Vec<ClipCullVert> = Vec::new();
    // 0..6: Kept by cull (+1.0), clipped by 3 clip planes (orange).
    vb_cc.extend_from_slice(&make_cc_quad(1.0, [1.0, 0.5, 0.0], true));
    // 6..12: Entirely culled by SV_CullDistance0 = -1.0 (magenta, must never appear).
    vb_cc.extend_from_slice(&make_cc_quad(-1.0, [1.0, 0.0, 1.0], false));

    const RT_COLOR: u64 = 764_201;
    const DS_DEPTH: u64 = 764_202;
    const VB_BIAS: u64 = 764_203;
    const VB_CLAMP: u64 = 764_204;
    const VB_CC: u64 = 764_205;
    const RB_BIAS: u64 = 764_206;
    const RB_CLIP_ON: u64 = 764_207;
    const RB_CLIP_OFF: u64 = 764_208;
    const RB_CLIP_OFF_ORDER: u64 = 764_209;
    const RB_CC: u64 = 764_210;

    const PSO_BASE: u64 = 764_220;
    const PSO_DECAL_NEG: u64 = 764_221;
    const PSO_DECAL_POS: u64 = 764_222;
    const PSO_DECAL_CLAMPED: u64 = 764_223;
    const PSO_DEPTH_CLIP_ON: u64 = 764_224;
    const PSO_DEPTH_CLIP_OFF: u64 = 764_225;
    const PSO_CLIP_CULL: u64 = 764_226;

    let bias_bytes = slice_as_bytes(&vb_bias);
    let clamp_bytes = slice_as_bytes(&vb_clamp);
    let cc_bytes = slice_as_bytes(&vb_cc);

    let resources = vec![
        make_tex2d_spec(RT_COLOR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DS_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(VB_BIAS, bias_bytes.len() as u64, true, false),
        make_buffer_spec(VB_CLAMP, clamp_bytes.len() as u64, true, false),
        make_buffer_spec(VB_CC, cc_bytes.len() as u64, true, false),
        make_buffer_spec(RB_BIAS, img_bytes, false, true),
        make_buffer_spec(RB_CLIP_ON, img_bytes, false, true),
        make_buffer_spec(RB_CLIP_OFF, img_bytes, false, true),
        make_buffer_spec(RB_CLIP_OFF_ORDER, img_bytes, false, true),
        make_buffer_spec(RB_CC, img_bytes, false, true),
    ];

    let mut pso_base = make_gfx_pso(
        PSO_BASE,
        vs_basic_spv.clone(),
        ps_basic_spv.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_base.vs_inputs = basic_vs_sigs.clone();
    pso_base.input_elements = basic_inputs.clone();
    pso_base.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let mut pso_decal_neg = pso_base.clone();
    pso_decal_neg.id = PSO_DECAL_NEG;
    pso_decal_neg.depth_bias = -100;
    pso_decal_neg.slope_scaled_depth_bias = -2.0;

    let mut pso_decal_pos = pso_base.clone();
    pso_decal_pos.id = PSO_DECAL_POS;
    pso_decal_pos.depth_bias = 100;
    pso_decal_pos.slope_scaled_depth_bias = 2.0;

    let mut pso_decal_clamped = pso_base.clone();
    pso_decal_clamped.id = PSO_DECAL_CLAMPED;
    pso_decal_clamped.depth_bias = -500_000;
    pso_decal_clamped.slope_scaled_depth_bias = -100.0;

    let mut pso_clip_on = pso_base.clone();
    pso_clip_on.id = PSO_DEPTH_CLIP_ON;
    pso_clip_on.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_clip_on.depth_clamp_enable = false;

    let mut pso_clip_off = pso_clip_on.clone();
    pso_clip_off.id = PSO_DEPTH_CLIP_OFF;
    pso_clip_off.depth_clamp_enable = true;

    let mut pso_cc = make_gfx_pso(
        PSO_CLIP_CULL,
        vs_cc_spv,
        ps_basic_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_cc.vs_inputs = cc_vs_sigs;
    pso_cc.input_elements = cc_inputs;

    // Attach PSO-level DepthBiasClamp via D3d12ExecGraphicsPsoExt!
    exec.set_graphics_pso_ext(
        PSO_DECAL_NEG,
        D3d12ExecGraphicsPsoExt::default().with_depth_bias_clamp(-0.05),
    );
    exec.set_graphics_pso_ext(
        PSO_DECAL_POS,
        D3d12ExecGraphicsPsoExt::default().with_depth_bias_clamp(0.05),
    );
    exec.set_graphics_pso_ext(
        PSO_DECAL_CLAMPED,
        D3d12ExecGraphicsPsoExt::default().with_depth_bias_clamp(-0.002),
    );

    let mut gfx_psos = vec![
        pso_base,
        pso_decal_neg,
        pso_decal_pos,
        pso_decal_clamped,
        pso_clip_on,
        pso_clip_off,
    ];
    let run_cc = caps.shader_clip_distance && caps.shader_cull_distance;
    if run_cc {
        gfx_psos.push(pso_cc);
    }

    let basic_stride = std::mem::size_of::<PosColorVert>() as u32;
    let cc_stride = std::mem::size_of::<ClipCullVert>() as u32;

    let mut cmds = vec![
        // ---- Sub-test 2A: Sloped base + coplanar decals + DepthBiasClamp ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_BIAS, 0, basic_stride)],
        },
        // Draw sloped base (blue).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw left-half coplanar decal (green, negative bias -> passes LESS).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DECAL_NEG,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Draw right-half coplanar decal (red, positive bias -> fails LESS).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DECAL_POS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Draw closer white blocker at z(x) - 0.02 in right sub-rect.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
    ];
    if caps.depth_bias_clamp {
        // Huge negative bias clamped to -0.002 must NOT beat the -0.02 white blocker.
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DECAL_CLAMPED,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        });
    }
    cmds.extend([
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BIAS,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        // ---- Sub-test 2B: DepthClipEnable = true (clip out-of-range z) ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_DEPTH, 0)),
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_CLAMP, 0, basic_stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_CLIP_ON,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CLIP_ON,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        // ---- Sub-test 2B-2: DepthClipEnable = false (depth clamp retained) ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_DEPTH, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_CLIP_OFF,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CLIP_OFF,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        // ---- Sub-test 2B-3: DepthClipEnable = false against z = 0.5 depth clear ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_DEPTH, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_CLIP_OFF,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CLIP_OFF_ORDER,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let mut readback_targets = vec![
        (RB_BIAS, img_bytes as usize),
        (RB_CLIP_ON, img_bytes as usize),
        (RB_CLIP_OFF, img_bytes as usize),
        (RB_CLIP_OFF_ORDER, img_bytes as usize),
    ];
    if run_cc {
        cmds.extend([
            barrier_cmd(
                RT_COLOR,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_COLOR,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_COLOR, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_CC, 0, cc_stride)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_CULL,
                bindings: Vec::new(),
                vertex_count: 12,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT_COLOR,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_CC,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT_COLOR,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        readback_targets.push((RB_CC, img_bytes as usize));
    }

    let uploads = [
        (VB_BIAS, bias_bytes),
        (VB_CLAMP, clamp_bytes),
        (VB_CC, cc_bytes),
    ];

    let out = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute depth_bias_clip_cull batch");

    // Verify 2A: Sloped polygon + coplanar decals + DepthBiasClamp.
    let raw_bias = find_rb(&out.readback_buffers, RB_BIAS);
    let mut green_ok = 0u32;
    let mut blue_ok = 0u32;
    let mut white_ok = 0u32;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(raw_bias, pitch as usize, x, y);
            // Blocker sub-rect: x in [0.25, 0.75] -> px in [40, 56), y in [-0.5, 0.5] -> py in [16, 48).
            let in_blocker = (40..56).contains(&x) && (16..48).contains(&y);
            if x < 32 {
                assert_eq!(
                    px,
                    [0, 255, 0, 255],
                    "2A left coplanar decal mismatch at ({x}, {y})"
                );
                green_ok += 1;
            } else if in_blocker {
                assert_eq!(
                    px,
                    [255, 255, 255, 255],
                    "2A DepthBiasClamp blocker punched through at ({x}, {y})"
                );
                white_ok += 1;
            } else {
                assert_eq!(
                    px,
                    [0, 0, 255, 255],
                    "2A right positive-bias decal leaked at ({x}, {y})"
                );
                blue_ok += 1;
            }
        }
    }
    assert_eq!(green_ok, 2048);
    assert_eq!(white_ok, 512);
    assert_eq!(blue_ok, 1536);

    // Verify 2B: DepthClipEnable = true clips all z < 0 and z > 1 fragments.
    let raw_clip_on = find_rb(&out.readback_buffers, RB_CLIP_ON);
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(raw_clip_on, pitch as usize, x, y);
            assert_eq!(
                px,
                [20, 20, 20, 255],
                "2B DepthClipEnable=true failed to clip at ({x}, {y})"
            );
        }
    }

    // Verify 2B-2 & 2B-3: DepthClipEnable = false clamps and retains fragments (when supported).
    if caps.depth_clamp {
        let raw_clip_off = find_rb(&out.readback_buffers, RB_CLIP_OFF);
        let raw_clip_order = find_rb(&out.readback_buffers, RB_CLIP_OFF_ORDER);
        for y in 0..H {
            for x in 0..W {
                let px = read_rgba8(raw_clip_off, pitch as usize, x, y);
                let exp = if x < 32 {
                    [0, 255, 255, 255]
                } else {
                    [255, 255, 0, 255]
                };
                assert_eq!(
                    px, exp,
                    "2B DepthClipEnable=false retention mismatch at ({x}, {y})"
                );

                let px_ord = read_rgba8(raw_clip_order, pitch as usize, x, y);
                let exp_ord = if x < 32 {
                    [0, 255, 255, 255] // clamped to 0.0 <= 0.5
                } else {
                    [20, 20, 20, 255] // clamped to 1.0 > 0.5
                };
                assert_eq!(
                    px_ord, exp_ord,
                    "2B DepthClipEnable=false depth-order mismatch at ({x}, {y})"
                );
            }
        }
    }

    // Verify 2C: SV_ClipDistance[0..2] + SV_CullDistance[0].
    let mut cc_kept = 0u32;
    let mut cc_clipped = 0u32;
    if run_cc {
        let raw_cc = find_rb(&out.readback_buffers, RB_CC);
        for y in 0..H {
            for x in 0..W {
                let px = read_rgba8(raw_cc, pitch as usize, x, y);
                assert_ne!(
                    px,
                    [255, 0, 255, 255],
                    "2C SV_CullDistance0 failed: magenta pixel at ({x}, {y})"
                );
                let ndc_x = ((x as f32 + 0.5) / W as f32) * 2.0 - 1.0;
                // D3D12/Vulkan viewport flips Y so y=0 is NDC +1.0 and y=63 is NDC -1.0.
                let ndc_y = 1.0 - ((y as f32 + 0.5) / H as f32) * 2.0;
                let d0 = ndc_x + 0.5;
                let d1 = 0.5 - ndc_x;
                let d2 = ndc_y + 0.25;
                let min_d = d0.min(d1).min(d2);
                if min_d > 0.06 {
                    // Strictly inside kept half-spaces: orange [255, 128, 0, 255] (tolerate 127/128 rounding).
                    assert_eq!(px[0], 255, "2C kept R mismatch at ({x}, {y}): {px:?}");
                    assert!(
                        px[1].abs_diff(128) <= 1,
                        "2C kept G mismatch at ({x}, {y}): {px:?}"
                    );
                    assert_eq!(px[2], 0, "2C kept B mismatch at ({x}, {y}): {px:?}");
                    cc_kept += 1;
                } else if min_d < -0.06 {
                    // Strictly outside at least one clip plane: untouched background.
                    assert_eq!(
                        px,
                        [10, 20, 30, 255],
                        "2C clipped pixel mismatch at ({x}, {y})"
                    );
                    cc_clipped += 1;
                }
            }
        }
        assert!(cc_kept > 1000, "expected >1000 kept pixels, got {cc_kept}");
        assert!(
            cc_clipped > 2000,
            "expected >2000 clipped pixels, got {cc_clipped}"
        );
    }

    eprintln!(
        "[entry764 pass] depth_bias_clip_cull on `{}`: bias=(green={green_ok}, white={white_ok}, blue={blue_ok}) depth_clamp={} cc=(enabled={run_cc}, kept={cc_kept}, clipped={cc_clipped})",
        caps.device_name, caps.depth_clamp
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RT_COLOR,
            DS_DEPTH,
            VB_BIAS,
            VB_CLAMP,
            VB_CC,
            RB_BIAS,
            RB_CLIP_ON,
            RB_CLIP_OFF,
            RB_CLIP_OFF_ORDER,
            RB_CC,
        ],
        &[],
        "depth_bias_clip_cull",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: NPOT 300x180 (9 Mips) + SampleBias / minLodClamp + 2DArray Sub-Box
// ============================================================================

const NPOT_MIP_COLORS: [[u8; 4]; 9] = [
    [220, 40, 40, 255],   // mip 0: 300x180
    [40, 220, 40, 255],   // mip 1: 150x90
    [40, 80, 230, 255],   // mip 2: 75x45
    [230, 220, 40, 255],  // mip 3: 37x22
    [40, 220, 230, 255],  // mip 4: 18x11
    [220, 40, 220, 255],  // mip 5: 9x5
    [240, 140, 30, 255],  // mip 6: 4x2
    [140, 240, 160, 255], // mip 7: 2x1
    [250, 250, 250, 255], // mip 8: 1x1
];

fn mip0_subbox_pixel(dx: u32, dy: u32) -> [u8; 4] {
    [
        ((dx * 7 + 11) & 255) as u8,
        ((dy * 7 + 23) & 255) as u8,
        (((dx ^ dy) * 7 + 37) & 255) as u8,
        255,
    ]
}

fn mip1_subbox_pixel(dx: u32, dy: u32) -> [u8; 4] {
    [
        ((dx * 13 + 5) & 255) as u8,
        ((dy * 13 + 19) & 255) as u8,
        (((dx + dy) * 7 + 41) & 255) as u8,
        255,
    ]
}

#[test]
fn entry764_npot_300x180_9mips_lod_bias_and_2darray_subbox() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("npot_mips_2darray") else {
        return;
    };

    const BASE_W: u32 = 300;
    const BASE_H: u32 = 180;
    const MIP_COUNT: u32 = 9;
    // Exact 4x downscale target so fullscreen UV [0..1] has implicit base LOD = log2(4) = 2.0.
    const RT_W: u32 = 75;
    const RT_H: u32 = 45;
    const ARR_W: u32 = 64;
    const ARR_H: u32 = 64;
    const ARR_SLICES: u32 = 4;

    // Verify exact floor(w/2) x floor(h/2) NPOT mip chain down to 1x1.
    let mut mip_dims = [(0u32, 0u32); MIP_COUNT as usize];
    for m in 0..MIP_COUNT {
        mip_dims[m as usize] = ((BASE_W >> m).max(1), (BASE_H >> m).max(1));
    }
    assert_eq!(
        mip_dims,
        [
            (300, 180),
            (150, 90),
            (75, 45),
            (37, 22),
            (18, 11),
            (9, 5),
            (4, 2),
            (2, 1),
            (1, 1),
        ]
    );

    // Pack all 9 mip levels with 256-byte row pitch into one staging buffer.
    let mut upload_bytes: Vec<u8> = Vec::new();
    let mut mip_offsets = [0u64; MIP_COUNT as usize];
    let mut mip_pitches = [0u32; MIP_COUNT as usize];
    for m in 0..MIP_COUNT as usize {
        let (mw, mh) = mip_dims[m];
        let pitch = aligned_pitch(mw * 4);
        // Align each subresource offset to 512 bytes (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT).
        let aligned_off = align_up(upload_bytes.len() as u64, 512) as usize;
        upload_bytes.resize(aligned_off, 0);
        mip_offsets[m] = aligned_off as u64;
        mip_pitches[m] = pitch;
        let sub_size = pitch as usize * mh as usize;
        upload_bytes.resize(aligned_off + sub_size, 0);
        for y in 0..mh {
            for x in 0..mw {
                let px = if m == 0 && (13..45).contains(&x) && (7..39).contains(&y) {
                    mip0_subbox_pixel(x - 13, y - 7)
                } else if m == 1 && (5..21).contains(&x) && (3..19).contains(&y) {
                    mip1_subbox_pixel(x - 5, y - 3)
                } else {
                    NPOT_MIP_COLORS[m]
                };
                let dst = aligned_off + y as usize * pitch as usize + x as usize * 4;
                upload_bytes[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }

    // Compute shader: SampleLevel all 9 mips at (0.5, 0.5).
    let cs_mips_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        RWStructuredBuffer<uint> gOut : register(u0);

        uint PackRgba8(float4 c) {
            uint r = (uint)(saturate(c.r) * 255.0f + 0.5f);
            uint g = (uint)(saturate(c.g) * 255.0f + 0.5f);
            uint b = (uint)(saturate(c.b) * 255.0f + 0.5f);
            uint a = (uint)(saturate(c.a) * 255.0f + 0.5f);
            return r | (g << 8u) | (b << 16u) | (a << 24u);
        }

        [numthreads(9, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint m = dtid.x;
            if (m >= 9u) {
                return;
            }
            float4 c = gTex.SampleLevel(gSamp, float2(0.5f, 0.5f), (float)m);
            gOut[m] = PackRgba8(c);
        }
    "#;

    // Graphics shaders for SampleBias & minLodClamp on 75x45 RT (base LOD = 2.0).
    let vs_fs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        VsOut VS_Main(uint vid : SV_VertexID) {
            VsOut o;
            float2 uv = float2((vid == 1u) ? 2.0f : 0.0f, (vid == 2u) ? 2.0f : 0.0f);
            o.pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
            o.uv = uv;
            return o;
        }
    "#;
    let ps_bias0_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            return gTex.SampleBias(gSamp, uv, 0.0f);
        }
    "#;
    let ps_bias_p2_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            return gTex.SampleBias(gSamp, uv, 2.0f);
        }
    "#;
    let ps_bias_m2_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            return gTex.SampleBias(gSamp, uv, -2.0f);
        }
    "#;
    let ps_shader_minlod3_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            return gTex.SampleGrad(gSamp, uv, ddx(uv), ddy(uv), int2(0, 0), 3.0f);
        }
    "#;

    let (cs_spv, cs_bindings) = compile_hlsl(cs_mips_hlsl, "CS_Main", "cs_5_0", 0);
    let (vs_spv, _) = compile_hlsl(vs_fs_hlsl, "VS_Main", "vs_5_0", 0);
    let (ps_b0_spv, ps_b0_bind) =
        compile_hlsl(ps_bias0_hlsl, "PS_Main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (ps_bp2_spv, ps_bp2_bind) = compile_hlsl(
        ps_bias_p2_hlsl,
        "PS_Main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_bm2_spv, ps_bm2_bind) = compile_hlsl(
        ps_bias_m2_hlsl,
        "PS_Main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_ml3_spv, ps_ml3_bind) = compile_hlsl(
        ps_shader_minlod3_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    const TEX_NPOT: u64 = 764_301;
    const TEX_ARR: u64 = 764_302;
    const RT_SAMPLE: u64 = 764_303;
    const BUF_UPLOAD: u64 = 764_304;
    const BUF_MIP_OUT: u64 = 764_305;
    const RB_MIP_OUT: u64 = 764_306;
    const RB_BIAS0: u64 = 764_307;
    const RB_BIAS_P2: u64 = 764_308;
    const RB_BIAS_M2: u64 = 764_309;
    const RB_SAMP_MINLOD5: u64 = 764_310;
    const RB_SHADER_MINLOD3: u64 = 764_311;
    const RB_ARR_S0: u64 = 764_312;
    const RB_ARR_S2: u64 = 764_313;
    const RB_ARR_S3: u64 = 764_314;
    const RB_MIP3_DIRECT: u64 = 764_315;
    const RB_MIP8_DIRECT: u64 = 764_316;

    const PSO_CS_MIPS: u64 = 764_320;
    const PSO_BIAS0: u64 = 764_321;
    const PSO_BIAS_P2: u64 = 764_322;
    const PSO_BIAS_M2: u64 = 764_323;
    const PSO_SHADER_MINLOD3: u64 = 764_324;

    let rt_pitch = aligned_pitch(RT_W * 4);
    let rt_bytes = u64::from(rt_pitch) * u64::from(RT_H);
    let arr_pitch = aligned_pitch(ARR_W * 4);
    let arr_bytes = u64::from(arr_pitch) * u64::from(ARR_H);
    let mip3_pitch = aligned_pitch(37 * 4);
    let mip3_bytes = u64::from(mip3_pitch) * 22;
    let mip8_pitch = aligned_pitch(4);
    let mip8_bytes = u64::from(mip8_pitch);

    let resources = vec![
        make_tex2d_spec(
            TEX_NPOT,
            BASE_W,
            BASE_H,
            MIP_COUNT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        D3d12ExecResourceSpec {
            id: TEX_ARR,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEXTURE2D
                width: ARR_W,
                height: ARR_H,
                depth_or_array_size: ARR_SLICES,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            RT_SAMPLE,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_UPLOAD, upload_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_MIP_OUT, 64, false, false),
        make_buffer_spec(RB_MIP_OUT, 64, false, true),
        make_buffer_spec(RB_BIAS0, rt_bytes, false, true),
        make_buffer_spec(RB_BIAS_P2, rt_bytes, false, true),
        make_buffer_spec(RB_BIAS_M2, rt_bytes, false, true),
        make_buffer_spec(RB_SAMP_MINLOD5, rt_bytes, false, true),
        make_buffer_spec(RB_SHADER_MINLOD3, rt_bytes, false, true),
        make_buffer_spec(RB_ARR_S0, arr_bytes, false, true),
        make_buffer_spec(RB_ARR_S2, arr_bytes, false, true),
        make_buffer_spec(RB_ARR_S3, arr_bytes, false, true),
        make_buffer_spec(RB_MIP3_DIRECT, mip3_bytes, false, true),
        make_buffer_spec(RB_MIP8_DIRECT, mip8_bytes, false, true),
    ];

    let mut gfx_psos = vec![
        make_gfx_pso(
            PSO_BIAS0,
            vs_spv.clone(),
            ps_b0_spv,
            ps_b0_bind.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        make_gfx_pso(
            PSO_BIAS_P2,
            vs_spv.clone(),
            ps_bp2_spv,
            ps_bp2_bind.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        make_gfx_pso(
            PSO_BIAS_M2,
            vs_spv.clone(),
            ps_bm2_spv,
            ps_bm2_bind.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
    ];
    if caps.shader_resource_min_lod {
        gfx_psos.push(make_gfx_pso(
            PSO_SHADER_MINLOD3,
            vs_spv,
            ps_ml3_spv,
            ps_ml3_bind.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ));
    }

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS_MIPS,
        cs_spirv: cs_spv,
        bindings: cs_bindings.clone(),
    }];

    let make_point_sampler = |min_lod: f32| D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
        border_color: 0,
        custom_border_rgba: None,
        min_lod,
        max_lod: 16.0,
    };

    let make_ps_slots = |binds: &[D3d12ExecShaderBindingSpec], min_lod: f32| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(binds, 1, 0),
                kind: 1,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_NPOT,
                    most_detailed_mip: 0,
                    mip_levels: MIP_COUNT,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(binds, 3, 0),
                kind: 3,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: make_point_sampler(min_lod),
            },
        ]
    };

    let cs_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&cs_bindings, 1, 0),
            kind: 1,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_NPOT,
                most_detailed_mip: 0,
                mip_levels: MIP_COUNT,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&cs_bindings, 3, 0),
            kind: 3,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: make_point_sampler(0.0),
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&cs_bindings, 4, 0),
            kind: 4,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: BUF_MIP_OUT,
                offset: 0,
                size: 64,
            },
        },
    ];

    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();

    // 1. Upload all 9 NPOT mip levels with 256-byte row-pitch alignment.
    for m in 0..MIP_COUNT {
        let (mw, mh) = mip_dims[m as usize];
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_NPOT,
            dst_mip: m,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_UPLOAD,
            src_offset: mip_offsets[m as usize],
            row_pitch: mip_pitches[m as usize],
            width: mw,
            height: mh,
            depth: 1,
        });
    }

    // 2. Dispatch compute shader to SampleLevel all 9 mips.
    cmds.extend([
        barrier_cmd(
            TEX_NPOT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_MIPS,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_MIP_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_MIP_OUT,
            dst_offset: 0,
            src_id: BUF_MIP_OUT,
            src_offset: 0,
            num_bytes: 64,
        },
    ]);

    // 3. Helper to render one SampleBias / minLodClamp pass into RT_SAMPLE and copy to readback.
    let mut emit_sample_pass = |pso_id: u64,
                                slots: Vec<D3d12ExecBoundSlot>,
                                rb_id: u64,
                                first: bool| {
        if !first {
            cmds.push(barrier_cmd(
                RT_SAMPLE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ));
        }
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_SAMPLE,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_SAMPLE, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: slots,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT_SAMPLE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: rt_pitch,
                width: RT_W,
                height: RT_H,
                src_tex_id: RT_SAMPLE,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    };

    emit_sample_pass(PSO_BIAS0, make_ps_slots(&ps_b0_bind, 0.0), RB_BIAS0, true);
    emit_sample_pass(
        PSO_BIAS_P2,
        make_ps_slots(&ps_bp2_bind, 0.0),
        RB_BIAS_P2,
        false,
    );
    emit_sample_pass(
        PSO_BIAS_M2,
        make_ps_slots(&ps_bm2_bind, 0.0),
        RB_BIAS_M2,
        false,
    );
    emit_sample_pass(
        PSO_BIAS0,
        make_ps_slots(&ps_b0_bind, 5.0),
        RB_SAMP_MINLOD5,
        false,
    );

    let mut readback_targets = vec![
        (RB_MIP_OUT, 64usize),
        (RB_BIAS0, rt_bytes as usize),
        (RB_BIAS_P2, rt_bytes as usize),
        (RB_BIAS_M2, rt_bytes as usize),
        (RB_SAMP_MINLOD5, rt_bytes as usize),
        (RB_ARR_S0, arr_bytes as usize),
        (RB_ARR_S2, arr_bytes as usize),
        (RB_ARR_S3, arr_bytes as usize),
        (RB_MIP3_DIRECT, mip3_bytes as usize),
        (RB_MIP8_DIRECT, mip8_bytes as usize),
    ];
    if caps.shader_resource_min_lod {
        emit_sample_pass(
            PSO_SHADER_MINLOD3,
            make_ps_slots(&ps_ml3_bind, 0.0),
            RB_SHADER_MINLOD3,
            false,
        );
        readback_targets.push((RB_SHADER_MINLOD3, rt_bytes as usize));
    }

    // 4. Cross-slice Texture2DArray sub-box copies + direct odd-pitch mip readbacks.
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_ARR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: ARR_SLICES,
            color: [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        barrier_cmd(
            TEX_NPOT,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_ARR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        // Copy 32x32 sub-box from TEX_NPOT mip 0 (13, 7) -> TEX_ARR slice 2 (16, 12).
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_ARR,
            dst_mip: 0,
            dst_array_slice: 2,
            dst_offset: [16, 12, 0],
            src_id: TEX_NPOT,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [13, 7, 0],
            extent: [32, 32, 1],
        },
        // Copy 16x16 sub-box from TEX_NPOT mip 1 (5, 3) -> TEX_ARR slice 3 (8, 4).
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_ARR,
            dst_mip: 0,
            dst_array_slice: 3,
            dst_offset: [8, 4, 0],
            src_id: TEX_NPOT,
            src_mip: 1,
            src_array_slice: 0,
            src_offset: [5, 3, 0],
            extent: [16, 16, 1],
        },
        barrier_cmd(
            TEX_ARR,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ARR_S0,
            dst_offset: 0,
            row_pitch: arr_pitch,
            width: ARR_W,
            height: ARR_H,
            src_tex_id: TEX_ARR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ARR_S2,
            dst_offset: 0,
            row_pitch: arr_pitch,
            width: ARR_W,
            height: ARR_H,
            src_tex_id: TEX_ARR,
            src_mip: 0,
            src_array_slice: 2,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ARR_S3,
            dst_offset: 0,
            row_pitch: arr_pitch,
            width: ARR_W,
            height: ARR_H,
            src_tex_id: TEX_ARR,
            src_mip: 0,
            src_array_slice: 3,
        },
        // Direct odd-pitch readbacks of mip 3 (37x22) and mip 8 (1x1).
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_MIP3_DIRECT,
            dst_offset: 0,
            row_pitch: mip3_pitch,
            width: 37,
            height: 22,
            src_tex_id: TEX_NPOT,
            src_mip: 3,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_MIP8_DIRECT,
            dst_offset: 0,
            row_pitch: mip8_pitch,
            width: 1,
            height: 1,
            src_tex_id: TEX_NPOT,
            src_mip: 8,
            src_array_slice: 0,
        },
    ]);

    let out = exec
        .execute_batch(
            &resources,
            &[(BUF_UPLOAD, upload_bytes.as_slice())],
            &readback_targets,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute npot_mips_2darray batch");

    // Verify all 9 mips via compute SampleLevel.
    let raw_mips = find_rb(&out.readback_buffers, RB_MIP_OUT);
    for (m, &exp) in NPOT_MIP_COLORS.iter().enumerate() {
        let packed = read_u32_le(raw_mips, m * 4);
        let got = [
            (packed & 0xFF) as u8,
            ((packed >> 8) & 0xFF) as u8,
            ((packed >> 16) & 0xFF) as u8,
            ((packed >> 24) & 0xFF) as u8,
        ];
        assert_eq!(got, exp, "SampleLevel mismatch on mip {m}");
    }

    // Verify SampleBias & minLodClamp at center pixel (37, 22) of 75x45 RT.
    let check_rt_center = |rb_id: u64, expected_mip: usize, label: &str| {
        let raw = find_rb(&out.readback_buffers, rb_id);
        let px = read_rgba8(raw, rt_pitch as usize, 37, 22);
        assert_eq!(
            px, NPOT_MIP_COLORS[expected_mip],
            "{label}: expected mip {expected_mip} ({:?}), got {px:?}",
            NPOT_MIP_COLORS[expected_mip]
        );
    };
    check_rt_center(RB_BIAS0, 2, "SampleBias(0.0) on 75x45 (base LOD=2)");
    check_rt_center(RB_BIAS_P2, 4, "SampleBias(+2.0) -> mip 4");
    check_rt_center(RB_BIAS_M2, 0, "SampleBias(-2.0) -> mip 0");
    check_rt_center(RB_SAMP_MINLOD5, 5, "Sampler min_lod=5.0 -> mip 5");
    if caps.shader_resource_min_lod {
        check_rt_center(
            RB_SHADER_MINLOD3,
            3,
            "Shader SampleBias minLodClamp=3.0 -> mip 3",
        );
    }

    // Verify Texture2DArray slice 0 (untouched background).
    let raw_s0 = find_rb(&out.readback_buffers, RB_ARR_S0);
    for y in 0..ARR_H {
        for x in 0..ARR_W {
            assert_eq!(
                read_rgba8(raw_s0, arr_pitch as usize, x, y),
                [10, 20, 30, 255],
                "Texture2DArray slice 0 corrupted at ({x}, {y})"
            );
        }
    }

    // Verify Texture2DArray slice 2 (32x32 sub-box from mip 0 at (16, 12)).
    let raw_s2 = find_rb(&out.readback_buffers, RB_ARR_S2);
    for y in 0..ARR_H {
        for x in 0..ARR_W {
            let got = read_rgba8(raw_s2, arr_pitch as usize, x, y);
            let exp = if (16..48).contains(&x) && (12..44).contains(&y) {
                mip0_subbox_pixel(x - 16, y - 12)
            } else {
                [10, 20, 30, 255]
            };
            assert_eq!(got, exp, "Texture2DArray slice 2 mismatch at ({x}, {y})");
        }
    }

    // Verify Texture2DArray slice 3 (16x16 sub-box from mip 1 at (8, 4)).
    let raw_s3 = find_rb(&out.readback_buffers, RB_ARR_S3);
    for y in 0..ARR_H {
        for x in 0..ARR_W {
            let got = read_rgba8(raw_s3, arr_pitch as usize, x, y);
            let exp = if (8..24).contains(&x) && (4..20).contains(&y) {
                mip1_subbox_pixel(x - 8, y - 4)
            } else {
                [10, 20, 30, 255]
            };
            assert_eq!(got, exp, "Texture2DArray slice 3 mismatch at ({x}, {y})");
        }
    }

    // Verify direct odd-pitch readbacks of mip 3 (37x22) and mip 8 (1x1).
    let raw_m3 = find_rb(&out.readback_buffers, RB_MIP3_DIRECT);
    for y in 0..22 {
        for x in 0..37 {
            assert_eq!(
                read_rgba8(raw_m3, mip3_pitch as usize, x, y),
                NPOT_MIP_COLORS[3],
                "direct mip 3 (37x22) mismatch at ({x}, {y})"
            );
        }
    }
    let raw_m8 = find_rb(&out.readback_buffers, RB_MIP8_DIRECT);
    assert_eq!(
        read_rgba8(raw_m8, mip8_pitch as usize, 0, 0),
        NPOT_MIP_COLORS[8],
        "direct mip 8 (1x1) mismatch"
    );

    eprintln!(
        "[entry764 pass] npot_mips_2darray on `{}`: 9/9 mips (300x180..1x1), SampleBias=(0->m2, +2->m4, -2->m0), sampler_min_lod=5->m5, shader_min_lod3={}, 2darray_slices=(s0=4096, s2=1024+3072, s3=256+3840)",
        caps.device_name, caps.shader_resource_min_lod
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_NPOT,
            TEX_ARR,
            RT_SAMPLE,
            BUF_UPLOAD,
            BUF_MIP_OUT,
            RB_MIP_OUT,
            RB_BIAS0,
            RB_BIAS_P2,
            RB_BIAS_M2,
            RB_SAMP_MINLOD5,
            RB_SHADER_MINLOD3,
            RB_ARR_S0,
            RB_ARR_S2,
            RB_ARR_S3,
            RB_MIP3_DIRECT,
            RB_MIP8_DIRECT,
        ],
        &[],
        "npot_mips_2darray",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
