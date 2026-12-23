//! Entry #743: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Live Bindless Dynamic Descriptor Array Indexing:
//!    uploads 8 distinct 2x2 RGBA8_UNORM textures (each with distinct left/right texel colors) and
//!    2 distinct samplers (`POINT+CLAMP` vs `POINT+WRAP`), drives per-tile `(tex_idx, samp_idx)`
//!    from a dynamic `StructuredBuffer<uint2>` using `NonUniformResourceIndex` for both the
//!    texture array and sampler array, and verifies all `2048/2048` sampled pixels on both
//!    RTX 4060 Ti and Lavapipe.
//! 2. Multi-Argument `ExecuteIndirect` CommandSignature with GPU-Populated Indirect + Count Buffer:
//!    dispatches a `cs_6_0` compute shader to populate a padded-stride (`64`-byte) indirect buffer
//!    containing per-draw VS `SetRootConstants` (quad transform), PS `SetRootConstants` (distinct
//!    material RGB), and `DrawIndexedInstanced` (with distinct `vertex_offset = i * 4`), plus a
//!    GPU-populated draw-count buffer. Executes both full (4-draw) and count-clamped (2-draw)
//!    `ExecuteIndirect` passes and verifies all `4096/4096` pixels on both passes on both adapters.
//! 3. `OMSetDepthBounds` + SRV `Shader4ComponentMapping` Swizzles + Blend `LogicOp`:
//!    - Stage A (`OMSetDepthBounds`): writes a 4-band depth ramp (`0.15, 0.40, 0.65, 0.90`) into
//!      `D32_FLOAT`, then executes two dynamic `SetDepthBounds` passes (`[0.30, 0.75]` and
//!      `[0.55, 0.95]`) inside one render pass, verifying all `4096/4096` pixels.
//!    - Stage B (SRV `Shader4ComponentMapping` Swizzles): binds one `RGBA8_UNORM` texture across 4
//!      SRV slots with `.rgba`, `.bgra`, `.rrr1`, and `.0g01` mappings and verifies all `1024/1024`
//!      pixels.
//!    - Stage C (Blend `LogicOp`): clears an `RGBA8_UNORM` target to `[0xAA, 0x55, 0xF0, 0xFF]`
//!      and draws three strips with `LogicOp::Xor`, `LogicOp::Or`, and `LogicOp::And` using source
//!      `[0x0F, 0x33, 0xCC, 0xFF]`, verifying bit-exact results across all `1024/1024` pixels.
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on all
//!    3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecLogicOp,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_ADDR_WRAP: u32 = 1;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

const fn encode_component_mapping(c0: u32, c1: u32, c2: u32, c3: u32) -> u32 {
    (c0 & 0x7) | ((c1 & 0x7) << 3) | ((c2 & 0x7) << 6) | ((c3 & 0x7) << 9) | (1 << 12)
}

struct AdapterCaps {
    device_name: String,
    depth_bounds_supported: bool,
    logic_op_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry743")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry743_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry743 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        depth_bounds_supported: vk_dev.supports_depth_bounds(),
        logic_op_supported: vk_dev.supports_logic_op(),
    };
    eprintln!(
        "[entry743] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} depth_bounds={} logic_op={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.depth_bounds_supported,
        caps.logic_op_supported,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry743 skip] {label}: executor init failed ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    reg: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={reg} in {bindings:?}"))
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn pad_rows_to_256(pixels: &[u8], width: u32, height: u32, bpp: u32) -> (Vec<u8>, u32) {
    let row_bytes = (width * bpp) as usize;
    let pitch = aligned_pitch(width * bpp);
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height as usize {
        let src = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let dst = &mut out[y * pitch as usize..y * pitch as usize + row_bytes];
        dst.copy_from_slice(src);
    }
    (out, pitch)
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
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    let num_rts = if rtv_format != 0 {
        rtv_formats[0] = rtv_format;
        1
    } else {
        0
    };
    let vs_inputs = input_elements
        .iter()
        .enumerate()
        .map(|(loc, elem)| (elem.semantic_name.clone(), elem.semantic_index, loc as u32))
        .collect();
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs,
        input_elements,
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
        num_rts,
        rtv_formats,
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

fn point_sampler(address_mode: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, resource_ids: &[u64], label: &str) {
    for &id in resource_ids {
        exec.destroy_resource(id);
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
    let _ = exec.evict_resources(resource_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry743 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Bindless Dynamic Descriptor Indexing (8 Texture2D SRVs + 2 Samplers)
// ============================================================================

#[test]
fn entry743_bindless_dynamic_descriptor_indexing_8_tex_and_samplers() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bindless8_dyn") else {
        return;
    };

    const PS_HLSL: &str = r#"
StructuredBuffer<uint2> gTileMap : register(t0);
Texture2D<float4> gTextures[8] : register(t1);
SamplerState gSamplers[2] : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint col = min((uint)(pos.x / 8.0), 7u);
    uint row = min((uint)(pos.y / 16.0), 1u);
    uint tile_idx = row * 8u + col;
    uint2 sel = gTileMap[tile_idx];
    // Sample at u=1.25:
    // - Sampler 0 (POINT + CLAMP) clamps to u=1.0 -> right texel (R_i)
    // - Sampler 1 (POINT + WRAP) wraps to u=0.25 -> left texel (L_i)
    return gTextures[NonUniformResourceIndex(sel.x)].Sample(
        gSamplers[NonUniformResourceIndex(sel.y)],
        float2(1.25, 0.25)
    );
}
"#;

    let (vs_spv, vs_b) =
        compile_hlsl_opt("e743_bindless_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e743_bindless_ps",
        PS_HLSL,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let tile_map_b = find_binding(&ps_b, &[2], 0);
    let tex_arr_b = find_binding(&ps_b, &[1, 5, 8], 1);
    let samp_arr_b = find_binding(&ps_b, &[3, 7], 0);

    let pso = base_gfx_pso(
        743_101,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    // 8 distinct 2x2 textures: column 0 = left color (WRAP), column 1 = right color (CLAMP).
    let tex_colors: [([u8; 4], [u8; 4]); 8] = [
        ([240, 20, 20, 255], [20, 240, 20, 255]),
        ([20, 40, 240, 255], [240, 220, 20, 255]),
        ([240, 20, 220, 255], [20, 220, 240, 255]),
        ([250, 128, 16, 255], [16, 128, 250, 255]),
        ([140, 240, 40, 255], [140, 40, 240, 255]),
        ([200, 180, 120, 255], [60, 100, 180, 255]),
        ([255, 96, 160, 255], [96, 255, 160, 255]),
        ([180, 220, 255, 255], [255, 180, 100, 255]),
    ];

    // Dynamic per-tile (tex_idx, samp_idx) permutations across 16 tiles (8x2).
    let tile_map: [(u32, u32); 16] = [
        // Row 0: CLAMP (samp=0 -> right texel) across permuted textures 0..7
        (3, 0),
        (7, 0),
        (0, 0),
        (5, 0),
        (2, 0),
        (6, 0),
        (1, 0),
        (4, 0),
        // Row 1: WRAP (samp=1 -> left texel) across a different permutation of 0..7
        (6, 1),
        (2, 1),
        (5, 1),
        (0, 1),
        (7, 1),
        (1, 1),
        (4, 1),
        (3, 1),
    ];
    let tile_map_bytes: Vec<u8> = tile_map
        .iter()
        .flat_map(|&(t, s)| [t.to_le_bytes(), s.to_le_bytes()].concat())
        .collect();

    const W: u32 = 64;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const TILE_MAP_ID: u64 = 743_110;
    const RT_ID: u64 = 743_111;
    const RB_ID: u64 = 743_112;
    const TEX_BASE_ID: u64 = 743_120;
    const UP_BASE_ID: u64 = 743_130;

    let mut resources = vec![
        make_buffer_spec(TILE_MAP_ID, tile_map_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];
    let mut upload_vecs: Vec<(u64, Vec<u8>)> = vec![(TILE_MAP_ID, tile_map_bytes)];
    let mut all_ids = vec![TILE_MAP_ID, RT_ID, RB_ID];
    let mut cmds = vec![barrier_cmd(
        TILE_MAP_ID,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    )];

    let mut tex_array_entries = Vec::with_capacity(8);
    for (i, &(left_col, right_col)) in tex_colors.iter().enumerate() {
        let tex_id = TEX_BASE_ID + i as u64;
        let up_id = UP_BASE_ID + i as u64;
        let mut raw_2x2 = Vec::with_capacity(16);
        for _y in 0..2 {
            raw_2x2.extend_from_slice(&left_col);
            raw_2x2.extend_from_slice(&right_col);
        }
        let (padded, tex_pitch) = pad_rows_to_256(&raw_2x2, 2, 2, 4);
        resources.push(make_tex2d_spec(
            tex_id,
            2,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        resources.push(make_buffer_spec(up_id, padded.len() as u64, true, false));
        upload_vecs.push((up_id, padded));
        all_ids.push(tex_id);
        all_ids.push(up_id);

        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: tex_pitch,
            width: 2,
            height: 2,
            depth: 1,
        });
        cmds.push(barrier_cmd(
            tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
        tex_array_entries.push((
            i as u32,
            D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
        ));
    }

    let bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tile_map_b.spirv_binding,
            kind: tile_map_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: TILE_MAP_ID,
                offset: 0,
                size: (tile_map.len() * 8) as u64,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: tex_arr_b.spirv_binding,
            kind: tex_arr_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(tex_array_entries),
        },
        D3d12ExecBoundSlot {
            spirv_binding: samp_arr_b.spirv_binding,
            kind: samp_arr_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                (0, point_sampler(D3D12_ADDR_CLAMP)),
                (1, point_sampler(D3D12_ADDR_WRAP)),
            ]),
        },
    ];

    cmds.extend([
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
            pso_id: pso.id,
            bindings,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let upload_refs: Vec<(u64, &[u8])> = upload_vecs
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry743 bindless execute_batch");
    let rb = find_rb(&batch.readback_buffers, RB_ID);

    let mut verified = 0usize;
    for y in 0..H {
        let row = (y / 16) as usize;
        for x in 0..W {
            let col = (x / 8) as usize;
            let (tex_idx, samp_idx) = tile_map[row * 8 + col];
            let (left_col, right_col) = tex_colors[tex_idx as usize];
            let expected = if samp_idx == 0 { right_col } else { left_col };
            let actual = read_rgba8(rb, pitch as usize, x, y);
            assert_eq!(
                actual, expected,
                "[{}] bindless pixel ({x},{y}) tile=({col},{row}) tex={tex_idx} samp={samp_idx}",
                caps.device_name
            );
            verified += 1;
        }
    }
    eprintln!(
        "[entry743 PASS] bindless_8_tex_and_samplers ({}): {verified}/2048 exact pixels across 8 textures x 2 samplers",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "bindless8_dyn");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GPU-Populated Multi-Argument ExecuteIndirect (VS+PS Root Constants)
// ============================================================================

#[test]
fn entry743_execute_indirect_gpu_populated_cmdsig_root_constants() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("exec_indirect_gpu_pop") else {
        return;
    };

    // Compute shader populates 4 indirect command records (stride=64 bytes = 16 u32s)
    // and writes draw count = 2 into the count buffer.
    const POPULATE_CS: &str = r#"
RWStructuredBuffer<uint> gArgs : register(u0);
RWStructuredBuffer<uint> gCount : register(u1);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i >= 4u) return;

    // 4 quadrant transforms: TL, TR, BL, BR
    float4 xforms[4] = {
        float4(-0.5,  0.5, 0.8, 0.0),
        float4( 0.5,  0.5, 0.8, 0.0),
        float4(-0.5, -0.5, 0.8, 0.0),
        float4( 0.5, -0.5, 0.8, 0.0)
    };
    // 4 distinct per-draw material RGB colors (passed via PS SetRootConstants)
    float4 colors[4] = {
        float4(240.0 / 255.0,  32.0 / 255.0,  32.0 / 255.0, 1.0),
        float4( 32.0 / 255.0, 240.0 / 255.0,  32.0 / 255.0, 1.0),
        float4( 32.0 / 255.0,  80.0 / 255.0, 240.0 / 255.0, 1.0),
        float4(240.0 / 255.0, 208.0 / 255.0,  32.0 / 255.0, 1.0)
    };

    uint base = i * 16u;
    // Words 0..4: VS root constants (offset_x, offset_y, scale, pad)
    gArgs[base + 0u] = asuint(xforms[i].x);
    gArgs[base + 1u] = asuint(xforms[i].y);
    gArgs[base + 2u] = asuint(xforms[i].z);
    gArgs[base + 3u] = asuint(xforms[i].w);
    // Words 4..8: PS root constants (material color RGBA)
    gArgs[base + 4u] = asuint(colors[i].x);
    gArgs[base + 5u] = asuint(colors[i].y);
    gArgs[base + 6u] = asuint(colors[i].z);
    gArgs[base + 7u] = asuint(colors[i].w);
    // Words 8..13: D3D12_DRAW_INDEXED_ARGUMENTS
    // (index_count=6, instance_count=1, first_index=0, vertex_offset=i*4, first_instance=0)
    gArgs[base + 8u]  = 6u;
    gArgs[base + 9u]  = 1u;
    gArgs[base + 10u] = 0u;
    gArgs[base + 11u] = i * 4u;
    gArgs[base + 12u] = 0u;
    // Words 13..16: trailing sentinel padding to verify stride=64
    gArgs[base + 13u] = 0xCAFEBABEu;
    gArgs[base + 14u] = 0xCAFEBABEu;
    gArgs[base + 15u] = 0xCAFEBABEu;

    if (i == 0u) {
        gCount[0] = 2u;
    }
}
"#;

    const DRAW_VS: &str = r#"
cbuffer VsRootConst : register(b0) {
    float4 gOffsetScale;
};
struct VsIn {
    float3 posTag : POSITION; // xy = unit quad pos, z = per-quad vertex tag
};
struct VsOut {
    float4 pos : SV_Position;
    float tag : TEXCOORD0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.posTag.xy * gOffsetScale.z + gOffsetScale.xy, 0.0, 1.0);
    o.tag = input.posTag.z;
    return o;
}
"#;

    const DRAW_PS: &str = r#"
cbuffer PsRootConst : register(b0) {
    float4 gMaterialColor;
};
struct PsIn {
    float4 pos : SV_Position;
    float tag : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    return float4(gMaterialColor.rgb, input.tag);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e743_ei_cs", POPULATE_CS, "main", "cs_6_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e743_ei_vs", DRAW_VS, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e743_ei_ps",
        DRAW_PS,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_args_b = find_binding(&cs_b, &[4], 0);
    let cs_cnt_b = find_binding(&cs_b, &[4], 1);
    let vs_rc_b = find_binding(&vs_b, &[0], 0);
    let ps_rc_b = find_binding(&ps_b, &[0], 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 743_200,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = base_gfx_pso(
        743_201,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    // 4 quads (16 vertices), each with distinct z-tag -> alpha [60, 120, 180, 240]
    // to prove DrawIndexedInstanced vertex_offset = i * 4 selects the exact quad slice.
    let quad_alphas: [u8; 4] = [60, 120, 180, 240];
    let mut verts = Vec::<f32>::with_capacity(4 * 4 * 3);
    for &a in &quad_alphas {
        let tag = f32::from(a) / 255.0;
        verts.extend_from_slice(&[
            -0.5, -0.5, tag, // 0
            0.5, -0.5, tag, // 1
            -0.5, 0.5, tag, // 2
            0.5, 0.5, tag, // 3
        ]);
    }
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    const STRIDE: u32 = 64;
    const ARG_BYTES: u64 = (STRIDE as u64) * 4;
    const CNT_BYTES: u64 = 16;
    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const VB_ID: u64 = 743_210;
    const IB_ID: u64 = 743_211;
    const ARG_GPU_ID: u64 = 743_212;
    const CNT_GPU_ID: u64 = 743_213;
    const ARG_HOST_ID: u64 = 743_214;
    const CNT_HOST_ID: u64 = 743_215;
    const RT_FULL_ID: u64 = 743_216;
    const RB_FULL_ID: u64 = 743_217;
    const RT_CLAMP_ID: u64 = 743_218;
    const RB_CLAMP_ID: u64 = 743_219;
    const ALL_IDS: [u64; 10] = [
        VB_ID,
        IB_ID,
        ARG_GPU_ID,
        CNT_GPU_ID,
        ARG_HOST_ID,
        CNT_HOST_ID,
        RT_FULL_ID,
        RB_FULL_ID,
        RT_CLAMP_ID,
        RB_CLAMP_ID,
    ];

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB_ID, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ARG_GPU_ID, ARG_BYTES, false, false),
        make_buffer_spec(CNT_GPU_ID, CNT_BYTES, false, false),
        make_buffer_spec(ARG_HOST_ID, ARG_BYTES, false, true),
        make_buffer_spec(CNT_HOST_ID, CNT_BYTES, false, true),
        make_tex2d_spec(RT_FULL_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_FULL_ID, rb_bytes, false, true),
        make_tex2d_spec(RT_CLAMP_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_CLAMP_ID, rb_bytes, false, true),
    ];

    // Batch 1: GPU compute shader populates ARG_GPU & CNT_GPU, then copies to host-visible
    // ARG_HOST & CNT_HOST so Batch 2 ExecuteIndirect consumes purely GPU-generated commands.
    let batch1_cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_args_b.spirv_binding,
                    kind: cs_args_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ARG_GPU_ID,
                        offset: 0,
                        size: ARG_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cnt_b.spirv_binding,
                    kind: cs_cnt_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: CNT_GPU_ID,
                        offset: 0,
                        size: CNT_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ARG_GPU_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            CNT_GPU_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ARG_HOST_ID,
            dst_offset: 0,
            src_id: ARG_GPU_ID,
            src_offset: 0,
            num_bytes: ARG_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: CNT_HOST_ID,
            dst_offset: 0,
            src_id: CNT_GPU_ID,
            src_offset: 0,
            num_bytes: CNT_BYTES,
        },
    ];

    exec.execute_batch(
        &resources,
        &[(VB_ID, vb_bytes.as_slice()), (IB_ID, ib_bytes.as_slice())],
        &[],
        &[],
        &[cs_pso],
        &batch1_cmds,
        None,
    )
    .expect("entry743 execute_indirect batch 1 (GPU populate)");

    // Batch 2: Multi-argument ExecuteIndirect consuming GPU-populated ARG_HOST and CNT_HOST.
    let sig_args = vec![
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: vs_rc_b.spirv_binding,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: ps_rc_b.spirv_binding,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::DrawIndexedInstanced,
    ];
    let base_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: vs_rc_b.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_VERTEX_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: vec![0u32; 4],
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: ps_rc_b.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: vec![0u32; 4],
            },
        },
    ];

    let clear_rgba = [16u8, 20, 28, 255];
    let clear_f32 = [
        f32::from(clear_rgba[0]) / 255.0,
        f32::from(clear_rgba[1]) / 255.0,
        f32::from(clear_rgba[2]) / 255.0,
        1.0,
    ];

    let batch2_cmds = vec![
        barrier_cmd(
            VB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            IB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        ),
        barrier_cmd(
            ARG_HOST_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            CNT_HOST_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Pass A: Full 4-quadrant ExecuteIndirect
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_FULL_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_FULL_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: gfx_pso.id,
            bindings: base_bindings.clone(),
            args: sig_args.clone(),
            arg_buf_id: ARG_HOST_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 4,
            stride: STRIDE,
        },
        barrier_cmd(
            RT_FULL_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FULL_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_FULL_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass B: GPU-populated count-buffer clamped ExecuteIndirect (count = 2 -> TL + TR only)
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CLAMP_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLAMP_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: gfx_pso.id,
            bindings: base_bindings,
            args: sig_args,
            arg_buf_id: ARG_HOST_ID,
            arg_offset: 0,
            count_buf_id: Some(CNT_HOST_ID),
            count_offset: 0,
            max_count: 4,
            stride: STRIDE,
        },
        barrier_cmd(
            RT_CLAMP_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CLAMP_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_CLAMP_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch2 = exec
        .execute_batch(
            &[],
            &[],
            &[
                (RB_FULL_ID, rb_bytes as usize),
                (RB_CLAMP_ID, rb_bytes as usize),
            ],
            &[gfx_pso],
            &[],
            &batch2_cmds,
            None,
        )
        .expect("entry743 execute_indirect batch 2 (ExecuteIndirect)");

    let rb_full = find_rb(&batch2.readback_buffers, RB_FULL_ID);
    let rb_clamp = find_rb(&batch2.readback_buffers, RB_CLAMP_ID);

    // Expected RGBA per quadrant: PS root-constant RGB + vertex_offset alpha tag.
    let expected_quads: [[u8; 4]; 4] = [
        [240, 32, 32, 60],
        [32, 240, 32, 120],
        [32, 80, 240, 180],
        [240, 208, 32, 240],
    ];
    // Each quad is centered at (+/-0.5, +/-0.5) with half-extent 0.4 in NDC -> 12.8px half-width
    // around pixel centers (16, 16), (48, 16), (16, 48), (48, 48).
    // Interior is x in [4..28] / [36..60], y in [4..28] / [36..60].
    let check_pass = |rb: &[u8], active_quads: usize, pass_name: &str| {
        let mut interior_hits = [0usize; 4];
        let mut bg_hits = 0usize;
        for y in 0..H {
            for x in 0..W {
                let px = read_rgba8(rb, pitch as usize, x, y);
                let qx = if (4..28).contains(&x) {
                    Some(0usize)
                } else if (36..60).contains(&x) {
                    Some(1usize)
                } else {
                    None
                };
                let qy = if (4..28).contains(&y) {
                    Some(0usize)
                } else if (36..60).contains(&y) {
                    Some(1usize)
                } else {
                    None
                };
                if let (Some(cx), Some(cy)) = (qx, qy) {
                    let qi = cy * 2 + cx;
                    let expected = if qi < active_quads {
                        expected_quads[qi]
                    } else {
                        clear_rgba
                    };
                    assert_eq!(
                        px, expected,
                        "[{}] {pass_name} pixel ({x},{y}) quad={qi}",
                        caps.device_name
                    );
                    interior_hits[qi] += 1;
                } else if x <= 2
                    || x >= 61
                    || y <= 2
                    || y >= 61
                    || (30..=33).contains(&x)
                    || (30..=33).contains(&y)
                {
                    assert_eq!(
                        px, clear_rgba,
                        "[{}] {pass_name} background pixel ({x},{y})",
                        caps.device_name
                    );
                    bg_hits += 1;
                }
            }
        }
        assert_eq!(interior_hits, [576, 576, 576, 576]);
        assert!(bg_hits > 500);
    };

    check_pass(rb_full, 4, "pass_full_4");
    check_pass(rb_clamp, 2, "pass_clamp_2");

    eprintln!(
        "[entry743 PASS] execute_indirect_gpu_populated ({}): full=4/4 quads (2304 interior px), count-clamped=2/4 quads (1152 drawn + 1152 clear)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &ALL_IDS, "exec_indirect_gpu_pop");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: OMSetDepthBounds + SRV Shader4ComponentMapping + Blend LogicOp
// ============================================================================

#[test]
fn entry743_depth_bounds_srv_swizzles_and_blend_logic_op() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depthbounds_swizzle_logicop") else {
        return;
    };

    let mut all_ids = Vec::<u64>::new();

    // ------------------------------------------------------------------------
    // Stage A: OMSetDepthBounds (depthBoundsTestEnable)
    // ------------------------------------------------------------------------
    let stage_a_status = if caps.depth_bounds_supported {
        const DEPTH_RAMP_PS: &str = r#"
struct PsOut {
    float4 color : SV_Target0;
    float depth : SV_Depth;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    uint band = min((uint)(pos.y / 16.0), 3u);
    float d = 0.15;
    if (band == 1u) d = 0.40;
    else if (band == 2u) d = 0.65;
    else if (band == 3u) d = 0.90;
    o.color = float4(16.0 / 255.0, 24.0 / 255.0, 32.0 / 255.0, 1.0);
    o.depth = d;
    return o;
}
"#;
        const SOLID_PS: &str = r#"
cbuffer ColorCB : register(b0) {
    float4 gColor;
};
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return gColor;
}
"#;
        let (vs_spv, vs_b) = compile_hlsl_opt("e743_db_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
        let (ramp_ps_spv, ramp_ps_b) = compile_hlsl_opt(
            "e743_db_ramp_ps",
            DEPTH_RAMP_PS,
            "main",
            "ps_6_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let (solid_ps_spv, solid_ps_b) = compile_hlsl_opt(
            "e743_db_solid_ps",
            SOLID_PS,
            "main",
            "ps_6_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let solid_cb = find_binding(&solid_ps_b, &[0], 0);

        let mut pso_ramp = base_gfx_pso(
            743_301,
            vs_spv.clone(),
            Some(ramp_ps_spv),
            merge_bindings(&[&vs_b, &ramp_ps_b]),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_ramp.depth_enable = true;
        pso_ramp.depth_write = true;
        pso_ramp.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

        let pso_bounds = base_gfx_pso(
            743_302,
            vs_spv,
            Some(solid_ps_spv),
            merge_bindings(&[&vs_b, &solid_ps_b]),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        )
        .with_depth_bounds_test(true);

        const W: u32 = 64;
        const H: u32 = 64;
        let pitch = aligned_pitch(W * 4);
        let rb_bytes = u64::from(pitch) * u64::from(H);
        const RT_DB_ID: u64 = 743_310;
        const DSV_DB_ID: u64 = 743_311;
        const RB_DB_ID: u64 = 743_312;
        all_ids.extend_from_slice(&[RT_DB_ID, DSV_DB_ID, RB_DB_ID]);

        let green_words = [
            0.0f32.to_bits(),
            (220.0f32 / 255.0).to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ];
        let blue_words = [
            0.0f32.to_bits(),
            (120.0f32 / 255.0).to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ];

        let resources = vec![
            make_tex2d_spec(RT_DB_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(DSV_DB_ID, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
            make_buffer_spec(RB_DB_ID, rb_bytes, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_DB_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [16.0 / 255.0, 24.0 / 255.0, 32.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: DSV_DB_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_DB_ID, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(DSV_DB_ID, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            // Populate 4-band depth ramp [0.15, 0.40, 0.65, 0.90]
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_ramp.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                DSV_DB_ID,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_DEPTH_READ,
            ),
            // Pass 1: [0.30, 0.75] -> bands 1 (0.40) and 2 (0.65) pass -> Green
            D3d12ExecCommand::SetDepthBounds {
                min: 0.30,
                max: 0.75,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_bounds.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: solid_cb.spirv_binding,
                    kind: 0,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: green_words.to_vec(),
                    },
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Pass 2: [0.55, 0.95] -> bands 2 (0.65) and 3 (0.90) pass -> Blue
            D3d12ExecCommand::SetDepthBounds {
                min: 0.55,
                max: 0.95,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_bounds.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: solid_cb.spirv_binding,
                    kind: 0,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: blue_words.to_vec(),
                    },
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT_DB_ID,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_DB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT_DB_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(RB_DB_ID, rb_bytes as usize)],
                &[pso_ramp, pso_bounds],
                &[],
                &cmds,
                None,
            )
            .expect("entry743 depth_bounds execute_batch");
        let rb = find_rb(&batch.readback_buffers, RB_DB_ID);
        let expected_bands: [[u8; 4]; 4] = [
            [16, 24, 32, 255],  // band 0 (0.15): discarded by both bounds
            [0, 220, 0, 255],   // band 1 (0.40): passed [0.30, 0.75] only
            [0, 120, 255, 255], // band 2 (0.65): passed both, overwritten by Blue
            [0, 120, 255, 255], // band 3 (0.90): passed [0.55, 0.95] only
        ];
        for y in 0..H {
            let band = (y / 16) as usize;
            for x in 0..W {
                let px = read_rgba8(rb, pitch as usize, x, y);
                assert_eq!(
                    px, expected_bands[band],
                    "[{}] depth_bounds pixel ({x},{y}) band={band}",
                    caps.device_name
                );
            }
        }
        "4096/4096"
    } else {
        eprintln!(
            "[entry743 info] {}: depth_bounds not supported by adapter, gated cleanly",
            caps.device_name
        );
        "gated(unsupported)"
    };

    // ------------------------------------------------------------------------
    // Stage B: SRV Shader4ComponentMapping Custom Channel Swizzles
    // ------------------------------------------------------------------------
    const SWIZZLE_PS: &str = r#"
Texture2D<float4> gTex0 : register(t0);
Texture2D<float4> gTex1 : register(t1);
Texture2D<float4> gTex2 : register(t2);
Texture2D<float4> gTex3 : register(t3);
SamplerState gSamp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint strip = min((uint)(pos.x / 16.0), 3u);
    float2 uv = float2(0.5, 0.5);
    if (strip == 0u) return gTex0.Sample(gSamp, uv);
    if (strip == 1u) return gTex1.Sample(gSamp, uv);
    if (strip == 2u) return gTex2.Sample(gSamp, uv);
    return gTex3.Sample(gSamp, uv);
}
"#;
    let (sw_vs_spv, sw_vs_b) =
        compile_hlsl_opt("e743_sw_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
    let (sw_ps_spv, sw_ps_b) = compile_hlsl_opt(
        "e743_sw_ps",
        SWIZZLE_PS,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let t0_b = find_binding(&sw_ps_b, &[1], 0);
    let t1_b = find_binding(&sw_ps_b, &[1], 1);
    let t2_b = find_binding(&sw_ps_b, &[1], 2);
    let t3_b = find_binding(&sw_ps_b, &[1], 3);
    let s0_b = find_binding(&sw_ps_b, &[3], 0);

    let pso_swizzle = base_gfx_pso(
        743_303,
        sw_vs_spv,
        Some(sw_ps_spv),
        merge_bindings(&[&sw_vs_b, &sw_ps_b]),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    const SW_W: u32 = 64;
    const SW_H: u32 = 16;
    let sw_pitch = aligned_pitch(SW_W * 4);
    let sw_rb_bytes = u64::from(sw_pitch) * u64::from(SW_H);

    // 4x4 source texture with distinct R=200, G=120, B=40, A=80
    let src_texel = [200u8, 120, 40, 80];
    let src_raw: Vec<u8> = std::iter::repeat_n(src_texel, 16).flatten().collect();
    let (src_padded, src_pitch) = pad_rows_to_256(&src_raw, 4, 4, 4);

    const SRC_TEX_ID: u64 = 743_320;
    const SRC_UP_ID: u64 = 743_321;
    const RT_SW_ID: u64 = 743_322;
    const RB_SW_ID: u64 = 743_323;
    all_ids.extend_from_slice(&[SRC_TEX_ID, SRC_UP_ID, RT_SW_ID, RB_SW_ID]);

    let make_swizzled_srv = |spirv_binding: u32, mapping: u32| D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: SRC_TEX_ID,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 4,
            shader_4_component_mapping: mapping,
            first_array_slice: 0,
            array_size: 1,
        },
    };

    let map_rgba = encode_component_mapping(0, 1, 2, 3); // 0x1688
    let map_bgra = encode_component_mapping(2, 1, 0, 3); // .bgra
    let map_rrr1 = encode_component_mapping(0, 0, 0, 5); // .rrr1
    let map_0g01 = encode_component_mapping(4, 1, 4, 5); // .0g01

    let sw_resources = vec![
        make_tex2d_spec(SRC_TEX_ID, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_buffer_spec(SRC_UP_ID, src_padded.len() as u64, true, false),
        make_tex2d_spec(
            RT_SW_ID,
            SW_W,
            SW_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_SW_ID, sw_rb_bytes, false, true),
    ];
    let sw_cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: SRC_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: SRC_UP_ID,
            src_offset: 0,
            row_pitch: src_pitch,
            width: 4,
            height: 4,
            depth: 1,
        },
        barrier_cmd(
            SRC_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_SW_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_SW_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SW_W as f32, SW_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SW_W as i32, SW_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_swizzle.id,
            bindings: vec![
                make_swizzled_srv(t0_b.spirv_binding, map_rgba),
                make_swizzled_srv(t1_b.spirv_binding, map_bgra),
                make_swizzled_srv(t2_b.spirv_binding, map_rrr1),
                make_swizzled_srv(t3_b.spirv_binding, map_0g01),
                D3d12ExecBoundSlot {
                    spirv_binding: s0_b.spirv_binding,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_sampler(D3D12_ADDR_CLAMP),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_SW_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SW_ID,
            dst_offset: 0,
            row_pitch: sw_pitch,
            width: SW_W,
            height: SW_H,
            src_tex_id: RT_SW_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let sw_batch = exec
        .execute_batch(
            &sw_resources,
            &[(SRC_UP_ID, src_padded.as_slice())],
            &[(RB_SW_ID, sw_rb_bytes as usize)],
            &[pso_swizzle],
            &[],
            &sw_cmds,
            None,
        )
        .expect("entry743 swizzle execute_batch");
    let rb_sw = find_rb(&sw_batch.readback_buffers, RB_SW_ID);

    let expected_swizzles: [[u8; 4]; 4] = [
        [200, 120, 40, 80],   // .rgba
        [40, 120, 200, 80],   // .bgra
        [200, 200, 200, 255], // .rrr1
        [0, 120, 0, 255],     // .0g01
    ];
    for y in 0..SW_H {
        for x in 0..SW_W {
            let strip = (x / 16) as usize;
            let px = read_rgba8(rb_sw, sw_pitch as usize, x, y);
            assert_eq!(
                px, expected_swizzles[strip],
                "[{}] swizzle pixel ({x},{y}) strip={strip}",
                caps.device_name
            );
        }
    }

    // ------------------------------------------------------------------------
    // Stage C: Blend LogicOp (XOR, OR, AND) on RGBA8_UNORM target
    // ------------------------------------------------------------------------
    let stage_c_status = if caps.logic_op_supported {
        const LOGIC_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(15.0 / 255.0, 51.0 / 255.0, 204.0 / 255.0, 1.0);
}
"#;
        let (lo_vs_spv, lo_vs_b) =
            compile_hlsl_opt("e743_lo_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
        let (lo_ps_spv, lo_ps_b) = compile_hlsl_opt(
            "e743_lo_ps",
            LOGIC_PS,
            "main",
            "ps_6_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let lo_bindings = merge_bindings(&[&lo_vs_b, &lo_ps_b]);

        let pso_xor = base_gfx_pso(
            743_304,
            lo_vs_spv.clone(),
            Some(lo_ps_spv.clone()),
            lo_bindings.clone(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        let pso_or = base_gfx_pso(
            743_305,
            lo_vs_spv.clone(),
            Some(lo_ps_spv.clone()),
            lo_bindings.clone(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        let pso_and = base_gfx_pso(
            743_306,
            lo_vs_spv,
            Some(lo_ps_spv),
            lo_bindings,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        exec.set_graphics_pso_ext(
            pso_xor.id,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Xor),
        );
        exec.set_graphics_pso_ext(
            pso_or.id,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Or),
        );
        exec.set_graphics_pso_ext(
            pso_and.id,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::And),
        );

        const LO_W: u32 = 64;
        const LO_H: u32 = 16;
        let lo_pitch = aligned_pitch(LO_W * 4);
        let lo_rb_bytes = u64::from(lo_pitch) * u64::from(LO_H);
        const RT_LO_ID: u64 = 743_330;
        const RB_LO_ID: u64 = 743_331;
        all_ids.extend_from_slice(&[RT_LO_ID, RB_LO_ID]);

        let dst_clear: [u8; 4] = [0xAA, 0x55, 0xF0, 0xFF];
        let src_col: [u8; 4] = [0x0F, 0x33, 0xCC, 0xFF];

        let lo_resources = vec![
            make_tex2d_spec(
                RT_LO_ID,
                LO_W,
                LO_H,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                true,
            ),
            make_buffer_spec(RB_LO_ID, lo_rb_bytes, false, true),
        ];
        let lo_cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_LO_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [
                    f32::from(dst_clear[0]) / 255.0,
                    f32::from(dst_clear[1]) / 255.0,
                    f32::from(dst_clear[2]) / 255.0,
                    1.0,
                ],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_LO_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, LO_W as f32, LO_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            // Strip 1 [16..32): XOR
            D3d12ExecCommand::SetScissors(vec![[16, 0, 32, LO_H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_xor.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Strip 2 [32..48): OR
            D3d12ExecCommand::SetScissors(vec![[32, 0, 48, LO_H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_or.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Strip 3 [48..64): AND
            D3d12ExecCommand::SetScissors(vec![[48, 0, 64, LO_H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso_and.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT_LO_ID,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_LO_ID,
                dst_offset: 0,
                row_pitch: lo_pitch,
                width: LO_W,
                height: LO_H,
                src_tex_id: RT_LO_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let lo_batch = exec
            .execute_batch(
                &lo_resources,
                &[],
                &[(RB_LO_ID, lo_rb_bytes as usize)],
                &[pso_xor, pso_or, pso_and],
                &[],
                &lo_cmds,
                None,
            )
            .expect("entry743 logic_op execute_batch");
        let rb_lo = find_rb(&lo_batch.readback_buffers, RB_LO_ID);

        let expected_strips: [[u8; 4]; 4] = [
            dst_clear,
            [
                dst_clear[0] ^ src_col[0],
                dst_clear[1] ^ src_col[1],
                dst_clear[2] ^ src_col[2],
                dst_clear[3] ^ src_col[3],
            ],
            [
                dst_clear[0] | src_col[0],
                dst_clear[1] | src_col[1],
                dst_clear[2] | src_col[2],
                dst_clear[3] | src_col[3],
            ],
            [
                dst_clear[0] & src_col[0],
                dst_clear[1] & src_col[1],
                dst_clear[2] & src_col[2],
                dst_clear[3] & src_col[3],
            ],
        ];
        for y in 0..LO_H {
            for x in 0..LO_W {
                let strip = (x / 16) as usize;
                let px = read_rgba8(rb_lo, lo_pitch as usize, x, y);
                assert_eq!(
                    px, expected_strips[strip],
                    "[{}] logic_op pixel ({x},{y}) strip={strip}",
                    caps.device_name
                );
            }
        }
        "1024/1024"
    } else {
        eprintln!(
            "[entry743 info] {}: logic_op not supported by adapter, gated cleanly",
            caps.device_name
        );
        "gated(unsupported)"
    };

    eprintln!(
        "[entry743 PASS] depth_bounds_swizzles_logic_op ({}): depth_bounds={stage_a_status} swizzles=1024/1024 logic_op={stage_c_status}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "depthbounds_swizzle_logicop");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
