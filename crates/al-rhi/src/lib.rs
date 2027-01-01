//! Thin from-scratch RHI trait definitions (Vulkan 1.3/1.4 + D3D12),
//! directional memory ownership classes, 2-level 64 KiB GPU VA page table,
//! 4 KiB small-texture pool + bounded reuse allocator, deterministic
//! reference draw oracles, and closed-loop adaptive VRAM control.

pub mod allocator;
pub mod async_compute;
pub mod cmd_translate;
pub mod csm_indirect;
pub mod d3d12;
pub mod d3d12_vk_exec;
pub mod deferred_mrt;
pub mod device_tuner;
pub mod drs;
pub mod enhanced_barriers;
pub mod frame_arena;
pub mod gpu_cull_hiz;
pub mod gpu_va;
pub mod hdr_post;
pub mod m6_boot;
pub mod m6_shader_pool;
pub mod m7_full_stack;
pub mod m8_perf_matrix;
pub mod meshlet_lod;
pub mod mip_streamer;
pub mod oracle;
pub mod pm4;
pub mod pso_cache;
pub mod pso_prewarm;
pub mod render_graph;
pub mod root_spill;
pub mod rt_hybrid;
pub mod skinning_particles;
pub mod swapchain;
pub mod taa_ibl;
pub mod tiled_ssao;
pub mod upscaler;
pub mod volumetric_ssr;
pub mod vulkan;
pub mod vulkan_3d;
pub mod vulkan_rt;
pub mod vulkan_streaming;
pub mod watchdog;
pub mod wsi;
pub mod wsi_presenter;
pub mod x11_pointer;

pub use allocator::{
    AllocatorConfig, DmaBufferHandle, DmaTransferReceipt, GpuResourceAllocator,
    PlacedResourceHandle, PlacedReuseKey, SmallTexSlabSize, SmallTextureAlloc, SmallTexturePool,
    DEFAULT_PER_FRAME_READBACK_CAP_BYTES, DEFAULT_REUSE_CACHE_CEILING_BYTES, SMALL_TEX_BLOCK_BYTES,
    SMALL_TEX_MAX_BYTES, STANDARD_TEXTURE_PLACEMENT_BYTES,
};
pub use async_compute::{
    select_async_compute_queue, AsyncComputeEnduranceEngine, AsyncComputeShaders,
    AsyncComputeTopology, AsyncComputeVerifyReport, FrameTimelinePlan, QueueFamilyProps,
    QueueSelection, TimelineDependencyStats, TimelineDependencyTracker, ASYNC_FRAMES_IN_FLIGHT,
};
pub use cmd_translate::{
    build_m5_pm4_bda_frag_spv, build_m5_pm4_preclamp_and_bda_comp_spv,
    execute_d3d12_translated_command_list, execute_m5_pm4_live,
    execute_translated_guest_command_list, preclamp_indirect_compute_args_cpu,
    preclamp_indirect_draw_args_cpu, reference_m5_pm4_scene_rgba8, validate_and_lower_command_list,
    CmdTranslateRunResult, DispatchIndirectArgs, GuestBarrier, GuestBufferDesc, GuestBufferId,
    GuestBufferRole, GuestCommand, GuestCommandList, GuestExecutionAssets, GuestImageDesc,
    GuestImageId, GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind,
    GuestResourceState, GuestResourceTarget, IndirectComputeBounds, IndirectComputePreClampReport,
    IndirectDrawBounds, IndirectPreClampReport, LoweredCommand, M5Pm4LiveResult,
    ValidatedCommandSchedule,
};
pub use csm_indirect::{
    build_m6_csm_indirect_params_comp_spv, build_m6_csm_main_vert_spv, build_m6_csm_pcf_frag_spv,
    build_m6_csm_preclamp_comp_spv, build_m6_csm_scene_mesh, build_m6_csm_shadow_vert_spv,
    execute_m6_csm_indirect, reference_m6_csm_pcf_scene_rgba8, CsmCpuReferenceOutput, CsmSceneData,
    M6CsmIndirectRunResult, VertexCsm3d, M6_CSM_CANARY_TAG, M6_CSM_FAR_BIAS,
    M6_CSM_HOSTILE_DISPATCH_X, M6_CSM_NEAR_BIAS, M6_CSM_PROOF_THREADS, M6_CSM_SAFETY_CAP,
    M6_CSM_SHADOW_AMBIENT, M6_CSM_SHADOW_SIZE, M6_CSM_SPLIT_VIEW_Z, M6_CSM_VALID_DISPATCH_X,
};
pub use d3d12::{
    enumerate_d3d12_adapters, probe_dxgi_display_capabilities, D3D12AdapterInfo, D3D12Device,
    DxgiDisplayProbe,
};
pub use d3d12_vk_exec::{
    compile_shader_container_to_spirv, detect_shader_container_kind, resolve_cache_root,
    ticks_to_ms, ticks_to_ns, ticks_to_seconds, timestamp_frequency_hz, D3d12ExecBatchResult,
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecEnhancedGlobalBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecFenceWaiter, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResolvedQuery, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtAsInputs, D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPrebuildInfo, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12ShaderContainerKind, D3d12VkExecutor, ExecCacheStats,
    ExecMemoryTrimStats, SwapchainEventTuple, D3D12_PIPELINE_STATISTICS_FIELD_COUNT,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP,
    DEFAULT_INLINE_UBO_FREE_CHUNK_CAP, GS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
pub use deferred_mrt::{
    build_m6_deferred_scene_frame, build_m6_mipmapped_albedo_rgba8, deferred_lighting_ubo_vec4s,
    execute_m6_mrt_deferred, reference_m6_deferred_scene_rgba8, M6MrtDeferredRunResult,
    M6MrtDeferredShaders, VertexMrt3d, VertexStreamRing, VertexStreamRingStats, M6_MRT_FRAME_COUNT,
    M6_VERTEX_RING_SLOTS,
};
pub use device_tuner::{
    AdaptivePipelinePlan, AsyncComputeExecutionPolicy, DeviceCapabilityProfile,
    DeviceCapabilitySignals, RtExecutionMode, SmallTexturePoolMode,
};
pub use drs::{
    DrsConfig, DrsDirection, DrsStepReport, DrsViewport, DynamicResolutionController,
    DRS_DEFAULT_HEIGHT, DRS_DEFAULT_WIDTH, DRS_MAX_SCALE, DRS_MIN_SCALE,
};
pub use frame_arena::{
    benchmark_frame_arena_zero_alloc, build_simulated_draw_command_list,
    translate_guest_commands_into_slot, ArenaCommand, ArenaDrawDescriptor, ArenaResourceBinding,
    ArenaTranslateReport, FrameArena, FrameArenaBenchReport, FrameSlotArena, FrameSlotGuard,
    FRAME_ARENA_SLOTS,
};
pub use gpu_cull_hiz::{
    build_m6_hiz_copy_depth_comp_spv, build_m6_hiz_cull_comp_spv, build_m6_hiz_downsample_comp_spv,
    build_m6_hiz_instanced_vert_spv, build_m6_hiz_lit_frag_spv, build_m6_hiz_occluder_vert_spv,
    build_m6_hiz_scene, execute_m6_gpu_cull_hiz, hiz_mip_dimensions, HizCullSceneData,
    InstanceCullGpu, M6GpuCullHizRunResult, VertexInstanceCube3d, VertexOccluder3d, M6_HIZ_HEIGHT,
    M6_HIZ_MIP_LEVELS, M6_HIZ_TOTAL_INSTANCES, M6_HIZ_WIDTH,
};
pub use gpu_va::{
    DirtyPageSpan, GpuVaPageTable, PageFlags, PageMapping, VaTranslation, GPU_PAGE_MASK,
    GPU_PAGE_SHIFT, GPU_PAGE_SIZE, GPU_VA_BITS, GPU_VA_LIMIT, L1_BITS, L1_ENTRY_COUNT, L2_BITS,
    L2_ENTRY_COUNT,
};
pub use hdr_post::{
    aces_filmic_scalar, build_m6_hdr_bloom_blur_frag_spv, build_m6_hdr_fullscreen_vert_spv,
    build_m6_hdr_scene_frag_spv, build_m6_hdr_scene_frame, build_m6_hdr_scene_vert_spv,
    build_m6_hdr_tonemap_frag_spv, execute_m6_hdr_drs, reference_m6_hdr_drs_rgba8,
    HdrCpuReferenceOutput, HdrDrsFrameTrace, M6HdrDrsRunResult, VertexHdr3d,
    M6_HDR_BLOOM_INTENSITY, M6_HDR_BRIGHT_THRESHOLD, M6_HDR_DRS_FRAME_COUNT,
};
pub use m6_boot::{
    build_m6_frame_pm4_stream, build_m6_pm4_resource_table, M6BootFrameResult, M6BootPipeline,
};
pub use m6_shader_pool::{
    compute_frame_percentiles_us, compute_warm_speedup, execute_m6_async_shader_pool,
    LiveShaderPsoPromoter, M6AsyncShaderPoolReport, M6_SHADER_POOL_FRAMES, M6_SHADER_POOL_WORKERS,
};
pub use m7_full_stack::{
    build_m7_fs_lighting_vol_comp_spv, build_m7_fs_taa_aces_comp_spv_for_size, M7FullStackConfig,
    M7FullStackFrameGpuMetrics, M7FullStackGpuReport, M7FullStackGpuSession, M7_FS_FRAME_COUNT,
    M7_FS_HEIGHT, M7_FS_SHADOW_SIZE, M7_FS_WIDTH,
};
pub use m8_perf_matrix::{
    execute_m8_perf_matrix, M8PerfCellReport, M8PerfMatrixReport, M8_MATRIX_MEASURED_FRAMES,
    M8_MATRIX_WARMUP_FRAMES, M8_PERF_MATRIX_CELLS,
};
pub use meshlet_lod::{
    build_m7_meshlet_cull_comp_spv, build_m7_meshlet_frag_spv, build_m7_meshlet_scene,
    build_m7_meshlet_vert_spv, execute_m7_meshlet_lod, M7MeshletLodRunResult, MeshletDescGpu,
    MeshletSceneData, ObjectDescGpu, VertexMeshlet3d, M7_LOD0_MAX_DIST, M7_LOD1_MAX_DIST,
    M7_MESHLET_HEIGHT, M7_MESHLET_OBJECT_COUNT, M7_MESHLET_WIDTH,
};
pub use mip_streamer::{
    mip_chain_resident_bytes, mip_level_bytes, MipStreamConfig, MipStreamManager, MipStreamStats,
    MipStreamStep, MipTextureSlot, MipTransition, VulkanMipStreamPool,
};
pub use oracle::{
    build_oracle_clear_color, build_oracle_gradient_triangle, build_oracle_textured_quad,
    compute_ssim_rgba8, diff_rgba8, downscale_rgba8_box_4x, encode_png_rgba8, fnv1a_64,
    init_reference_queue_and_fence, oracle_quad_texels, run_all_m2_oracles, sha256, sha256_hex,
    CommandList, CommandOp, CullMode, OracleFrameOutput, OraclePipelineDesc, OracleTextureHandle,
    OracleVertex, ReferenceRhiDevice, ResourceState, ScissorRect, ViewportRect, WindingOrder,
    ORACLE_TARGET_SIZE, ORACLE_TEXTURE_SIZE,
};
pub use pm4::{
    decode_pm4_stream, decode_resource_state_tag, decode_type3_header, encode_resource_state_tag,
    encode_type3_header, Pm4DecodeOutput, Pm4EventKind, Pm4IndexType, Pm4IndirectDispatchRecord,
    Pm4IndirectDrawRecord, Pm4Opcode, Pm4PacketHeader, Pm4ResourceTable, Pm4StreamEncoder,
    CTX_REG_BLEND_STATE, CTX_REG_CLEAR_COLOR_A, CTX_REG_CLEAR_COLOR_B, CTX_REG_CLEAR_COLOR_G,
    CTX_REG_CLEAR_COLOR_R, CTX_REG_CLEAR_DEPTH, CTX_REG_COLOR_TARGET_ID, CTX_REG_DEPTH_STATE,
    CTX_REG_DEPTH_TARGET_ID, CTX_REG_PASS_CONTROL, CTX_REG_TARGET_HEIGHT, CTX_REG_TARGET_WIDTH,
    CTX_REG_VIEWPORT_SCISSOR_BASE, INDIRECT_COMMAND_MIN_STRIDE_BYTES, PM4_IT_ACQUIRE_MEM,
    PM4_IT_DISPATCH_DIRECT, PM4_IT_DISPATCH_INDIRECT, PM4_IT_DRAW_INDEX_2,
    PM4_IT_DRAW_INDEX_INDIRECT, PM4_IT_DRAW_INDEX_INDIRECT_MULTI, PM4_IT_EVENT_WRITE,
    PM4_IT_INDEX_BASE, PM4_IT_INDEX_TYPE, PM4_IT_NOP, PM4_IT_SET_CONTEXT_REG, PM4_IT_SET_SH_REG,
    PM4_MAX_USER_DATA_DWORDS, PM4_PACKET_TYPE_3, PM4_SHADER_TYPE_COMPUTE, PM4_SHADER_TYPE_GRAPHICS,
    SH_REG_PIPELINE_ID, SH_REG_STORAGE_BASE, SH_REG_TEXTURE_BASE, SH_REG_UBO_BASE,
    SH_REG_USER_DATA_BASE, SH_REG_VERTEX_BUFFER_BASE,
};
pub use pso_cache::{
    build_m5_pso_matrix_scene, execute_m5_pso_blend_matrix, is_pool_exhaustion_vk_result,
    reference_m5_pso_matrix_rgba8, AdaptiveDescriptorPoolManager, BlendMode, DescriptorPoolChunk,
    DescriptorPoolError, DescriptorPoolManagerConfig, DescriptorPoolManagerStats,
    DescriptorPoolRing, DescriptorPoolRingStats, DescriptorPoolSlot, M5PsoMatrixRunResult,
    PsoCache, PsoCacheStats, PsoKey, PsoMatrixDraw, DEFAULT_FRAMES_IN_FLIGHT, M5_PSO_MATRIX_FRAMES,
    VK_ERROR_FRAGMENTED_POOL, VK_ERROR_OUT_OF_POOL_MEMORY,
};
pub use pso_prewarm::{
    default_prewarm_worker_count, detect_hardware_parallelism, PipelineKey, PrewarmConfig,
    PrewarmPriority, PrewarmStats, PrewarmSubmitOutcome, PrewarmSubmitStatus, PsoCompiler,
    PsoPrewarmEnqueueOutcome, PsoPrewarmEnqueueStatus, PsoPrewarmQueue, PsoPrewarmQueueConfig,
    PsoPrewarmQueueTelemetry, PsoPrewarmReport, PsoPrewarmer, WarmupManifest, WarmupManifestEntry,
    PREWARM_MANIFEST_MAGIC, PREWARM_MANIFEST_VERSION,
};
pub use render_graph::{
    build_m5_render_graph_scene_mesh, build_m6_animated_scene_mesh, execute_m5_render_graph,
    reference_m5_render_graph_scene_rgba8, CompiledRenderGraph, DrawIndexedIndirectArgs,
    GraphAccessState, GraphBarrierOp, GraphPassId, GraphResourceDesc, GraphResourceId,
    GraphResourceKind, M5RenderGraphRunResult, M5RenderGraphShaders, PassKind, PassResourceAccess,
    RenderGraph, RenderPassNode, ScheduledPass, M5_SHADOW_MAP_SIZE,
};
pub use root_spill::{
    RootArgumentAllocation, RootSpillRing, VulkanRootSpillRing, DEFAULT_ROOT_SPILL_RING_BYTES,
    INLINE_SPILL_PREFIX_BYTES, INLINE_SPILL_PREFIX_DWORDS, PUSH_CONSTANT_BUDGET_BYTES,
    PUSH_CONSTANT_BUDGET_DWORDS, ROOT_SPILL_ALIGN_BYTES, ROOT_SPILL_FLAG_ACTIVE,
    SPILL_TRAILER_BYTES,
};
pub use rt_hybrid::{
    build_m7_rt_gbuffer_frag_spv, build_m7_rt_gbuffer_vert_spv, build_m7_rt_hybrid_comp_spv,
    build_m7_rt_hybrid_scene, execute_m7_rt_hybrid, reference_m7_rt_hybrid_cpu, BlasMeshData,
    M7RtHybridRunResult, RtHybridInstanceGpu, RtHybridOracleOutput, RtHybridSceneData,
    RtHybridUniforms, TlasInstanceDesc, VertexRtHybrid3d, M7_RT_BLAS_COUNT, M7_RT_HEIGHT,
    M7_RT_INSTANCE_COUNT, M7_RT_OFFSCREEN_ARCH_ID, M7_RT_WIDTH,
};
pub use skinning_particles::{
    build_m6_particle_frag_spv, build_m6_particle_reset_comp_spv, build_m6_particle_sim_comp_spv,
    build_m6_particle_vert_spv, build_m6_skin_mesh_frag_spv, build_m6_skin_mesh_vert_spv,
    build_m6_skinning_comp_spv, build_m6_skinning_particles_scene, compute_skeleton_frame_palette,
    cpu_skin_vertices, cpu_step_particles, execute_m6_skinning_particles,
    M6SkinningParticlesRunResult, ParticleGpu, ParticleIndirectAndStats, ParticleSimUniforms,
    SkinPaletteUniforms, SkinSceneUniforms, SkinningParticlesSceneData, VertexRestSkinned,
    VertexSkinnedOut, M6_PARTICLE_COUNT, M6_SKIN_BONE_COUNT, M6_SKIN_FRAME_COUNT, M6_SKIN_HEIGHT,
    M6_SKIN_WIDTH,
};
pub use swapchain::{
    probe_display_capabilities, DisplayProbeReport, PresentMode, SwapchainBackbufferView,
    SwapchainBridge, SwapchainCapabilities, SwapchainColorFormat, SwapchainConfig, SwapchainState,
};
pub use taa_ibl::{
    build_m6_taa_geom_frag_spv, build_m6_taa_geom_vert_spv, build_m6_taa_ibl_scene,
    build_m6_taa_resolve_comp_spv, build_m6_taa_skybox_frag_spv, build_m6_taa_skybox_vert_spv,
    build_procedural_ibl_cubemap_rgba16f, evaluate_procedural_sunset_sky, execute_m6_taa_ibl,
    halton_jitter_px, halton_sequence, M6TaaIblRunResult, TaaIblSceneData, TaaResolveUniforms,
    TaaSceneUniforms, VertexTaa3d, M6_IBL_CUBE_MIPS, M6_IBL_CUBE_SIZE, M6_TAA_FRAME_COUNT,
    M6_TAA_HEIGHT, M6_TAA_WIDTH,
};
pub use tiled_ssao::{
    build_m6_ssao_bilateral_blur_comp_spv, build_m6_ssao_raw_comp_spv,
    build_m6_tiled_gbuffer_frag_spv, build_m6_tiled_gbuffer_vert_spv,
    build_m6_tiled_light_cull_comp_spv, build_m6_tiled_shade_comp_spv, build_m6_tiled_ssao_scene,
    execute_m6_tiled_ssao, M6TiledSsaoRunResult, PointLightGpu, TiledSceneUniforms,
    TiledSsaoSceneData, VertexTiled3d, M6_SSAO_KERNEL_SAMPLES, M6_TILED_HEIGHT,
    M6_TILED_LIGHT_COUNT, M6_TILED_TILES_X, M6_TILED_TILES_Y, M6_TILED_TILE_SIZE,
    M6_TILED_TOTAL_TILES, M6_TILED_WIDTH,
};
pub use upscaler::{
    build_easu_upscale_comp_spv, build_rcas_sharpen_comp_spv, build_upscaler_comparison_1280x720,
    execute_m8_upscaler, hash_rgba8_pair, upscale_easu_rcas_cpu_reference, M8UpscalerPathMetrics,
    M8UpscalerReport, UpscalerUniforms, M8_UPSCALER_DEFAULT_RCAS_SHARPNESS, M8_UPSCALER_DST_HEIGHT,
    M8_UPSCALER_DST_WIDTH, M8_UPSCALER_MEASURED_FRAMES, M8_UPSCALER_SRC_HEIGHT,
    M8_UPSCALER_SRC_WIDTH, M8_UPSCALER_WARMUP_FRAMES,
};
pub use volumetric_ssr::{
    build_m7_ssr_comp_spv, build_m7_vol_fog_comp_spv, build_m7_vol_ssr_geom_frag_spv,
    build_m7_vol_ssr_geom_vert_spv, build_m7_volumetric_ssr_scene, execute_m7_volumetric_ssr,
    reference_m7_volumetric_ssr_cpu, M7VolumetricSsrRunResult, VertexVolSsr3d,
    VolumetricSsrSceneData, VolumetricSsrUniforms, M7_OCCLUDER_COUNT, M7_SSR_MAX_STEPS,
    M7_VOL_FOG_STEPS, M7_VOL_SSR_HEIGHT, M7_VOL_SSR_WIDTH,
};
pub use vulkan::{
    enumerate_vulkan_adapters, enumerate_vulkan_instance_extensions, VulkanAdapterInfo,
    VulkanDevice, VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, VK_SUBGROUP_FEATURE_BALLOT_BIT,
    VK_SUBGROUP_FEATURE_BASIC_BIT, VK_SUBGROUP_FEATURE_CLUSTERED_BIT, VK_SUBGROUP_FEATURE_QUAD_BIT,
    VK_SUBGROUP_FEATURE_SHUFFLE_BIT, VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
    VK_SUBGROUP_FEATURE_VOTE_BIT,
};
pub use vulkan_3d::{
    apply_e2e_frame_scene_shift, build_m4_3d_scene_mesh, build_m4_3d_texture_rgba8,
    execute_rdna2_3d_graphics, execute_rdna2_3d_graphics_with_assets, reference_3d_scene_rgba8,
    reference_3d_scene_with_clear_and_mesh_rgba8, reference_3d_scene_with_mesh_rgba8,
    Graphics3dRunResult, Vertex3d, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH,
};
pub use vulkan_rt::{
    execute_m6_wave_ballot, execute_m7_shader_isa_parity, execute_rdna2_4k_rtoff,
    execute_rdna2_4k_rton, execute_rdna2_compute_alu, execute_rdna2_compute_loop,
    execute_rdna2_expanded_tex_branch, execute_rdna2_pkrtz, execute_rdna2_rayquery_triangle,
    execute_rdna2_ubo_compute, execute_rdna2_valu, ComputeAluRunResult, ComputeLoopRunResult,
    ExpandedTexBranchRunResult, M6WaveBallotRunResult, M7ShaderIsaParityResult, Parity4kRunResult,
    PkrtzRunResult, RayQueryRunResult, UboComputeRunResult, UboPassDispatchResult, ValuRunResult,
    M4_4K_HEIGHT, M4_4K_READBACK_CHUNK_BYTES, M4_4K_WIDTH, VALU_MAX_ULP,
};
pub use vulkan_streaming::{
    ExternalVulkanPressure, VendorImageAlignmentInfo, VulkanPlacedBlock, VulkanSmallTextureHandle,
    VulkanStreamingConfig, VulkanStreamingEngine, VulkanStreamingStats,
    VulkanUnpooledTextureHandle,
};
pub use watchdog::{
    MemoryGrowthWatchdog, MemorySample, WatchdogConfig, WatchdogStatus, WatchdogVerdict,
};
pub use wsi::{
    detect_host_session_hint, negotiate_wsi_extensions, probe_host_wsi, run_resize_smoke,
    SurfacePresentStatus, VendorDriverKind, VendorDriverProfile, WsiExtensionSet, WsiPlatform,
    WsiResizeAction, WsiResizeSmokeReport, WsiSessionHint, WsiSurfaceController,
};
pub use wsi_presenter::{
    build_swapchain_demo_frag_spv, build_swapchain_demo_vert_spv, drain_linux_virtual_hwnd_events,
    linux_virtual_hwnd_async_key_state, linux_virtual_hwnd_cursor_pos, linux_virtual_hwnd_key_down,
    post_close_to_linux_virtual_hwnd, query_external_hwnd_client_extent,
    register_linux_virtual_hwnd, run_swapchain_demo, unregister_linux_virtual_hwnd,
    update_linux_virtual_hwnd_extent, update_linux_virtual_hwnd_title, CapturedSwapchainRgba8,
    LiveSwapchainConfig, LiveSwapchainMetrics, LiveSwapchainSourceImage, LiveVkSwapchain,
    MouseState, SwapchainDemoConfig, SwapchainDemoReport, SwapchainPresentOutcome,
    SwapchainSurfaceTarget, VirtualWindowEvent, SWAPCHAIN_FRAMES_IN_FLIGHT,
};
pub use x11_pointer::{
    decode_xcb_pointer_event, translate_xcb_button_event, translate_xcb_crossing_event,
    translate_xcb_motion_event, translate_xcb_pointer_event, translate_xcb_typed_pointer_event,
    xcb_button_press_event_t, xcb_button_release_event_t, xcb_enter_notify_event_t,
    xcb_leave_notify_event_t, xcb_motion_notify_event_t, XcbPointerEvent, XCB_BUTTON_INDEX_1,
    XCB_BUTTON_INDEX_2, XCB_BUTTON_INDEX_3, XCB_BUTTON_INDEX_4, XCB_BUTTON_INDEX_5,
    XCB_BUTTON_INDEX_6, XCB_BUTTON_INDEX_7, XCB_BUTTON_MASK_1, XCB_BUTTON_MASK_2,
    XCB_BUTTON_MASK_3, XCB_BUTTON_PRESS, XCB_BUTTON_RELEASE, XCB_ENTER_NOTIFY,
    XCB_EVENT_MASK_BUTTON_PRESS, XCB_EVENT_MASK_BUTTON_RELEASE, XCB_EVENT_MASK_ENTER_WINDOW,
    XCB_EVENT_MASK_LEAVE_WINDOW, XCB_EVENT_MASK_POINTER_MOTION, XCB_LEAVE_NOTIFY,
    XCB_MOD_MASK_CONTROL, XCB_MOD_MASK_SHIFT, XCB_MOTION_NOTIFY, XCB_POINTER_EVENT_MASK,
    XCB_RESPONSE_TYPE_MASK, XCB_SEND_EVENT_BIT, XCB_WHEEL_DELTA,
};

use al_core::{AlError, ErrorKind};

/// Guaranteed minimum push constant range size in bytes per Vulkan specification.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/chap47.html#limits-maxPushConstantsSize
pub const VULKAN_MIN_PUSH_CONSTANT_BYTES: u32 = 128;

/// Supported graphics backend implementations behind the thin `al-rhi` seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Vulkan,
    D3D12,
}

/// Five-class directional memory ownership model separating upload, readback,
/// GPU-private, CPU-private, and coherent-aliased allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryClass {
    CpuPrivate,
    GpuPrivate,
    Upload,
    Readback,
    CoherentAliased,
}

/// Vulkan 1.3/1.4 feature and extension capabilities required by `al-rhi`.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_descriptor_indexing.html
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanCapabilities {
    pub api_version_major: u16,
    pub api_version_minor: u16,
    pub descriptor_indexing: bool,
    pub update_after_bind: bool,
    pub partially_bound: bool,
    pub runtime_descriptor_array: bool,
    pub buffer_device_address: bool,
    pub push_descriptor: bool,
    pub timeline_semaphore: bool,
    pub memory_budget: bool,
    pub memory_priority: bool,
    pub pageable_device_local_memory: bool,
    pub ray_query: bool,
    pub ray_tracing_pipeline: bool,
    pub mesh_shader: bool,
    pub task_shader: bool,
    pub fragment_shading_rate: bool,
    pub depth_bounds: bool,
    pub sparse_binding: bool,
    pub sparse_residency_buffer: bool,
    pub sparse_residency_image_2d: bool,
    pub subgroup_size_control: bool,
    /// Default subgroup (wave) size reported by the driver; `0` if unknown.
    pub subgroup_size: u32,
    /// Smallest / largest selectable subgroup size (`VK_EXT_subgroup_size_control`); `0` if unknown.
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub push_constant_limit_bytes: u32,
}

impl VulkanCapabilities {
    /// Returns `true` when 64-lane subgroups (RDNA `Wave64`) can run: either the default
    /// subgroup size is 64, or `VK_EXT_subgroup_size_control` lets the pipeline request 64.
    #[must_use]
    pub const fn supports_wave64(&self) -> bool {
        self.subgroup_size == 64
            || (self.subgroup_size_control
                && self.min_subgroup_size <= 64
                && self.max_subgroup_size >= 64)
    }

    /// Returns `true` when both Vulkan sparse binding and sparse 2D image residency are enabled
    /// for D3D12 tiled / reserved resource support.
    #[must_use]
    pub const fn supports_tiled_resources(&self) -> bool {
        self.sparse_binding && self.sparse_residency_image_2d
    }

    /// Returns `true` when the Vulkan device satisfies the mandatory AnotherLayer baseline:
    /// Vulkan >= 1.3, descriptor indexing (`updateAfterBind` + `partiallyBound` +
    /// `runtimeDescriptorArray`), `VK_KHR_buffer_device_address`,
    /// `VK_KHR_push_descriptor`, `VK_KHR_timeline_semaphore`, and >= 128 B push constants.
    #[must_use]
    pub const fn meets_baseline(&self) -> bool {
        let ver_ok = (self.api_version_major > 1)
            || (self.api_version_major == 1 && self.api_version_minor >= 3);
        ver_ok
            && self.descriptor_indexing
            && self.update_after_bind
            && self.partially_bound
            && self.runtime_descriptor_array
            && self.buffer_device_address
            && self.push_descriptor
            && self.timeline_semaphore
            && self.push_constant_limit_bytes >= VULKAN_MIN_PUSH_CONSTANT_BYTES
    }
}

/// D3D12 feature capabilities for the Windows reference oracle backend.
// Spec: https://microsoft.github.io/DirectX-Specs/d3d/ResourceBinding.html
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3D12Capabilities {
    pub shader_model_major: u8,
    pub shader_model_minor: u8,
    pub resource_binding_tier: u8,
    pub dxr_tier: u8,
    pub enhanced_barriers: bool,
    pub gpu_upload_heap_supported: bool,
}

impl D3D12Capabilities {
    /// Returns `true` when the D3D12 adapter meets SM 6.6 + ResourceBindingTier 3 baseline.
    #[must_use]
    pub const fn meets_baseline(&self) -> bool {
        let sm_ok = (self.shader_model_major > 6)
            || (self.shader_model_major == 6 && self.shader_model_minor >= 6);
        sm_ok && self.resource_binding_tier >= 3
    }
}

/// Unified capability descriptor exposed by any `GraphicsDevice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RhiCapabilities {
    pub backend: BackendKind,
    pub device_name: String,
    pub adapter_luid: [u8; 8],
    pub vulkan: Option<VulkanCapabilities>,
    pub d3d12: Option<D3D12Capabilities>,
}

impl RhiCapabilities {
    /// Verifies that the active backend satisfies AnotherLayer baseline bindless and sync invariants.
    #[must_use]
    pub fn supports_baseline_bindless(&self) -> bool {
        match self.backend {
            BackendKind::Vulkan => self
                .vulkan
                .as_ref()
                .is_some_and(VulkanCapabilities::meets_baseline),
            BackendKind::D3D12 => self
                .d3d12
                .as_ref()
                .is_some_and(D3D12Capabilities::meets_baseline),
        }
    }
}

/// Opaque timeline fence identifier managed by a `GraphicsDevice`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FenceHandle(pub u64);

/// Logical command queue class mapped across D3D12 command lists and Vulkan queue families.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_command_list_type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandQueueKind {
    Direct,
    Compute,
    Copy,
}

impl CommandQueueKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Compute => "compute",
            Self::Copy => "copy",
        }
    }
}

/// Creation descriptor for a `GraphicsDevice` command queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandQueueDesc {
    pub kind: CommandQueueKind,
    pub priority: i32,
    pub label: String,
}

/// Opaque command queue identifier managed by a `GraphicsDevice`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommandQueueHandle(pub u64);

/// Live video-memory telemetry snapshot from `VK_EXT_memory_budget` or `IDXGIAdapter3`.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub external_process_bytes: u64,
    pub timestamp_ns: u64,
}

impl MemoryBudgetSnapshot {
    /// Validates that the driver reported a usable, non-zero budget.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.budget_bytes > 0
    }

    /// Returns available device-local headroom in bytes (`0` if over budget).
    #[must_use]
    pub const fn headroom_bytes(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.used_bytes)
    }

    /// Returns bytes used beyond the reported budget (`0` if within budget).
    #[must_use]
    pub const fn oversubscribed_bytes(&self) -> u64 {
        self.used_bytes.saturating_sub(self.budget_bytes)
    }

    /// Returns `true` when reported usage exceeds a valid non-zero budget.
    #[must_use]
    pub const fn is_oversubscribed(&self) -> bool {
        self.budget_bytes > 0 && self.used_bytes > self.budget_bytes
    }

    /// Returns normalized available headroom in `[0.0, 1.0]` (`0.0` if invalid or over budget).
    #[must_use]
    pub fn headroom_ratio(&self) -> f32 {
        if self.budget_bytes == 0 {
            return 0.0;
        }
        let ratio = (self.headroom_bytes() as f64 / self.budget_bytes as f64) as f32;
        if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Returns normalized utilization `used_bytes / budget_bytes` (clamped at `2.0`).
    #[must_use]
    pub fn utilization_ratio(&self) -> f32 {
        if self.budget_bytes == 0 {
            return 0.0;
        }
        let ratio = (self.used_bytes as f64 / self.budget_bytes as f64) as f32;
        if ratio.is_finite() {
            ratio.clamp(0.0, 2.0)
        } else {
            0.0
        }
    }
}

/// Thin graphics backend seam implemented by `Vulkan` and `D3D12` backends.
pub trait GraphicsDevice {
    fn backend_kind(&self) -> BackendKind;
    fn capabilities(&self) -> &RhiCapabilities;
    fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError>;
    fn create_command_queue(
        &mut self,
        desc: CommandQueueDesc,
    ) -> Result<CommandQueueHandle, AlError>;
    fn create_fence(&mut self, initial_value: u64) -> Result<FenceHandle, AlError>;
    fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError>;
}

/// Discrete pressure bands used strictly for hysteresis dwell tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureLevel {
    Nominal,
    Elevated,
    Critical,
}

/// Scale-invariant configuration for the closed-loop adaptive VRAM controller.
/// Uses normalized utilization ratios only — never hardcoded VRAM capacity cliffs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveBudgetConfig {
    pub ema_alpha: f32,
    pub enter_elevated_ratio: f32,
    pub exit_elevated_ratio: f32,
    pub enter_critical_ratio: f32,
    pub exit_critical_ratio: f32,
    pub hysteresis_dwell_frames: u32,
    pub min_reported_budget_scale: f32,
}

impl Default for AdaptiveBudgetConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.25,
            enter_elevated_ratio: 0.82,
            exit_elevated_ratio: 0.74,
            enter_critical_ratio: 0.92,
            exit_critical_ratio: 0.85,
            hysteresis_dwell_frames: 16,
            min_reported_budget_scale: 0.65,
        }
    }
}

impl AdaptiveBudgetConfig {
    /// Validates normalized threshold ordering and hysteresis invariants.
    pub fn validate(&self) -> Result<(), AlError> {
        if !(0.0 < self.ema_alpha && self.ema_alpha <= 1.0) {
            return Err(AlError::invalid_input(
                "rhi::budget",
                "ema_alpha must lie in (0.0, 1.0]",
            ));
        }
        if !(0.0 < self.exit_elevated_ratio
            && self.exit_elevated_ratio < self.enter_elevated_ratio
            && self.enter_elevated_ratio < self.enter_critical_ratio
            && self.exit_critical_ratio < self.enter_critical_ratio
            && self.exit_elevated_ratio < self.exit_critical_ratio)
        {
            return Err(AlError::invalid_input(
                "rhi::budget",
                "hysteresis enter/exit ratios must be strictly ordered",
            ));
        }
        if !(0.1..=1.0).contains(&self.min_reported_budget_scale) {
            return Err(AlError::invalid_input(
                "rhi::budget",
                "min_reported_budget_scale must lie in [0.1, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Smooth actuator outputs emitted per frame by `AdaptiveVramController`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetActuators {
    pub pressure_level: PressureLevel,
    pub smoothed_utilization: f32,
    pub throttle_factor: f32,
    pub transient_aliasing_bias: f32,
    pub idle_pool_retire_aggressiveness: f32,
    pub reported_budget_clamp_ratio: f32,
}

/// Closed-loop adaptive VRAM controller driven solely by live memory-budget utilization.
/// Responds smoothly in both directions (fast-attack pressure escalation and damped recovery).
#[derive(Debug, Clone)]
pub struct AdaptiveVramController {
    config: AdaptiveBudgetConfig,
    initialized: bool,
    smoothed_utilization: f32,
    pressure_level: PressureLevel,
    below_exit_dwell: u32,
    last_throttle_factor: f32,
    last_timestamp_ns: Option<u64>,
    timestamp_stalls: u64,
    monotonic_regressions: u64,
    emergency_trims: u64,
}

/// Maximum downward throttle release step per frame so recovery stays smooth
/// without snapping instantly from throttled to full allocation caps.
const MAX_THROTTLE_RELEASE_PER_FRAME: f32 = 0.25;

impl AdaptiveVramController {
    /// Constructs a validated controller with the given normalized thresholds.
    pub fn new(config: AdaptiveBudgetConfig) -> Result<Self, AlError> {
        config.validate()?;
        Ok(Self {
            config,
            initialized: false,
            smoothed_utilization: 0.0,
            pressure_level: PressureLevel::Nominal,
            below_exit_dwell: 0,
            last_throttle_factor: 0.0,
            last_timestamp_ns: None,
            timestamp_stalls: 0,
            monotonic_regressions: 0,
            emergency_trims: 0,
        })
    }

    /// Returns the current discrete hysteresis band.
    #[must_use]
    pub const fn pressure_level(&self) -> PressureLevel {
        self.pressure_level
    }

    /// Returns the current smoothed utilization ratio.
    #[must_use]
    pub const fn smoothed_utilization(&self) -> f32 {
        self.smoothed_utilization
    }

    /// Returns the number of consecutive frames below the current band exit ratio.
    #[must_use]
    pub const fn below_exit_dwell(&self) -> u32 {
        self.below_exit_dwell
    }

    /// Returns the count of immediate emergency escalations triggered by oversubscription
    /// or critical spikes.
    #[must_use]
    pub const fn emergency_trims(&self) -> u64 {
        self.emergency_trims
    }

    /// Returns the count of identical consecutive timestamps observed.
    #[must_use]
    pub const fn timestamp_stalls(&self) -> u64 {
        self.timestamp_stalls
    }

    /// Returns the count of non-monotonic (backwards) timestamp samples observed.
    #[must_use]
    pub const fn monotonic_regressions(&self) -> u64 {
        self.monotonic_regressions
    }

    /// Ingests a live `MemoryBudgetSnapshot` and computes smooth bidirectional actuators.
    pub fn update(&mut self, snapshot: &MemoryBudgetSnapshot) -> Result<BudgetActuators, AlError> {
        if !snapshot.is_valid() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::budget",
                "spurious memory budget snapshot with zero budget_bytes",
            ));
        }

        if let Some(prev_ts) = self.last_timestamp_ns {
            if snapshot.timestamp_ns < prev_ts {
                self.monotonic_regressions = self.monotonic_regressions.saturating_add(1);
            } else if snapshot.timestamp_ns == prev_ts {
                self.timestamp_stalls = self.timestamp_stalls.saturating_add(1);
            }
        }
        self.last_timestamp_ns = Some(snapshot.timestamp_ns);

        let raw_util = snapshot.utilization_ratio();
        let oversubscribed = snapshot.is_oversubscribed();
        let critical_spike = oversubscribed || raw_util >= self.config.enter_critical_ratio;

        if !self.initialized {
            self.smoothed_utilization = raw_util;
            self.initialized = true;
            if oversubscribed {
                self.emergency_trims = self.emergency_trims.saturating_add(1);
            }
        } else if oversubscribed && self.smoothed_utilization < raw_util {
            // Fast-attack on real oversubscription (heapUsage > heapBudget) so idle caches
            // return VRAM to the OS on frame 1 instead of waiting multiple EMA cycles.
            self.smoothed_utilization = raw_util;
            self.emergency_trims = self.emergency_trims.saturating_add(1);
        } else {
            let base_alpha = self.config.ema_alpha;
            // Faster upward response during critical spikes; normal EMA for minor noise
            // and downward recovery.
            let a = if critical_spike && raw_util > self.smoothed_utilization {
                base_alpha.max(0.65)
            } else {
                base_alpha
            };
            let next = a * raw_util + (1.0 - a) * self.smoothed_utilization;
            self.smoothed_utilization = if next.is_finite() {
                next.clamp(0.0, 2.0)
            } else {
                raw_util
            };
        }

        let u = self.smoothed_utilization;
        match self.pressure_level {
            PressureLevel::Nominal => {
                self.below_exit_dwell = 0;
                if oversubscribed || u >= self.config.enter_critical_ratio {
                    self.pressure_level = PressureLevel::Critical;
                } else if u >= self.config.enter_elevated_ratio {
                    self.pressure_level = PressureLevel::Elevated;
                }
            }
            PressureLevel::Elevated => {
                if oversubscribed || u >= self.config.enter_critical_ratio {
                    self.pressure_level = PressureLevel::Critical;
                    self.below_exit_dwell = 0;
                } else if u <= self.config.exit_elevated_ratio {
                    self.below_exit_dwell = self.below_exit_dwell.saturating_add(1);
                    if self.below_exit_dwell >= self.config.hysteresis_dwell_frames {
                        self.pressure_level = PressureLevel::Nominal;
                        self.below_exit_dwell = 0;
                    }
                } else {
                    self.below_exit_dwell = 0;
                }
            }
            PressureLevel::Critical => {
                if !oversubscribed && u <= self.config.exit_critical_ratio {
                    self.below_exit_dwell = self.below_exit_dwell.saturating_add(1);
                    if self.below_exit_dwell >= self.config.hysteresis_dwell_frames {
                        self.pressure_level = if u <= self.config.exit_elevated_ratio {
                            PressureLevel::Nominal
                        } else {
                            PressureLevel::Elevated
                        };
                        self.below_exit_dwell = 0;
                    }
                } else {
                    self.below_exit_dwell = 0;
                }
            }
        }

        let target_throttle = if oversubscribed {
            1.0
        } else {
            match self.pressure_level {
                PressureLevel::Nominal => 0.0,
                PressureLevel::Elevated | PressureLevel::Critical => {
                    let span = (self.config.enter_critical_ratio - self.config.exit_elevated_ratio)
                        .max(1e-4);
                    let t = ((u - self.config.exit_elevated_ratio) / span).clamp(0.0, 1.0);
                    // Smoothstep avoids hard slope discontinuities at band boundaries.
                    t * t * (3.0 - 2.0 * t)
                }
            }
        };

        // Allow immediate upward escalation for safety, while rate-limiting downward release
        // so pool caps and caches glide back smoothly without snapping in a single frame.
        let throttle_factor = if target_throttle >= self.last_throttle_factor {
            target_throttle
        } else {
            (self.last_throttle_factor - MAX_THROTTLE_RELEASE_PER_FRAME).max(target_throttle)
        }
        .clamp(0.0, 1.0);
        self.last_throttle_factor = throttle_factor;

        let clamp_drop = 1.0 - self.config.min_reported_budget_scale;
        let reported_budget_clamp_ratio = if oversubscribed {
            // Real OS oversubscription (used_bytes > budget_bytes): apply the full
            // emergency budget clamp immediately so titles evict on frame 1.
            (1.0 - throttle_factor * clamp_drop).clamp(0.0, 1.0)
        } else if raw_util <= self.config.exit_elevated_ratio {
            // Plenty of real OS headroom: report the full truthful budget without
            // keeping a stale post-teardown clamp during hysteresis dwell.
            1.0
        } else {
            // Elevated/critical utilization while still under the OS budget: reserve
            // at most a smooth fraction of the remaining headroom so reported_budget
            // never drops below live used_bytes (no phantom oversubscription).
            let headroom = (1.0 - raw_util).clamp(0.0, 1.0);
            let headroom_reserve = headroom * throttle_factor * clamp_drop;
            (1.0 - headroom_reserve).clamp(self.config.min_reported_budget_scale, 1.0)
        };

        Ok(BudgetActuators {
            pressure_level: self.pressure_level,
            smoothed_utilization: u,
            throttle_factor,
            transient_aliasing_bias: throttle_factor,
            idle_pool_retire_aggressiveness: throttle_factor,
            reported_budget_clamp_ratio,
        })
    }
}

#[cfg(test)]
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serializes live GPU / ICD loader / DXGI unit tests within `al-rhi` so parallel
/// `cargo test -p al-rhi --lib` runs never race inside driver `vkCreateInstance` /
/// `vkDestroyInstance` or `LoadLibrary`/`dlopen` initialization paths.
#[cfg(test)]
pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDevice {
        caps: RhiCapabilities,
        budget: MemoryBudgetSnapshot,
        next_queue_id: u64,
        next_fence_id: u64,
        last_queue_desc: Option<CommandQueueDesc>,
        last_signaled: Option<(FenceHandle, u64)>,
    }

    impl GraphicsDevice for MockDevice {
        fn backend_kind(&self) -> BackendKind {
            self.caps.backend
        }

        fn capabilities(&self) -> &RhiCapabilities {
            &self.caps
        }

        fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
            Ok(self.budget)
        }

        fn create_command_queue(
            &mut self,
            desc: CommandQueueDesc,
        ) -> Result<CommandQueueHandle, AlError> {
            let id = self.next_queue_id;
            self.next_queue_id += 1;
            self.last_queue_desc = Some(desc);
            Ok(CommandQueueHandle(id))
        }

        fn create_fence(&mut self, _initial_value: u64) -> Result<FenceHandle, AlError> {
            let id = self.next_fence_id;
            self.next_fence_id += 1;
            Ok(FenceHandle(id))
        }

        fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError> {
            self.last_signaled = Some((fence, value));
            Ok(())
        }
    }

    fn snap(used_ratio: f64, budget_gib: u64) -> MemoryBudgetSnapshot {
        let budget_bytes = budget_gib * 1024 * 1024 * 1024;
        let used_bytes = ((budget_bytes as f64) * used_ratio) as u64;
        MemoryBudgetSnapshot {
            used_bytes,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns: 1,
        }
    }

    #[test]
    fn vulkan_and_d3d12_baseline_capability_checks() {
        let vk_caps = RhiCapabilities {
            backend: BackendKind::Vulkan,
            device_name: "Mock Vulkan GPU".to_owned(),
            adapter_luid: [1; 8],
            vulkan: Some(VulkanCapabilities {
                api_version_major: 1,
                api_version_minor: 3,
                descriptor_indexing: true,
                update_after_bind: true,
                partially_bound: true,
                runtime_descriptor_array: true,
                buffer_device_address: true,
                push_descriptor: true,
                timeline_semaphore: true,
                memory_budget: true,
                memory_priority: true,
                pageable_device_local_memory: true,
                ray_query: true,
                ray_tracing_pipeline: true,
                mesh_shader: true,
                task_shader: true,
                fragment_shading_rate: true,
                depth_bounds: true,
                sparse_binding: true,
                sparse_residency_buffer: true,
                sparse_residency_image_2d: true,
                subgroup_size_control: true,
                subgroup_size: 32,
                min_subgroup_size: 32,
                max_subgroup_size: 32,
                push_constant_limit_bytes: 128,
            }),
            d3d12: None,
        };
        assert!(vk_caps.supports_baseline_bindless());

        let mut dev = MockDevice {
            caps: vk_caps,
            budget: snap(0.5, 8),
            next_queue_id: 1,
            next_fence_id: 1,
            last_queue_desc: None,
            last_signaled: None,
        };
        let queue = dev
            .create_command_queue(CommandQueueDesc {
                kind: CommandQueueKind::Direct,
                priority: 0,
                label: "main-direct".to_owned(),
            })
            .expect("queue created");
        assert_eq!(queue, CommandQueueHandle(1));
        assert_eq!(
            dev.last_queue_desc.as_ref().map(|d| d.kind),
            Some(CommandQueueKind::Direct)
        );
        let fence = dev.create_fence(0).expect("fence created");
        dev.signal_fence(fence, 42).expect("fence signaled");
        assert_eq!(dev.last_signaled, Some((fence, 42)));
        assert_eq!(dev.backend_kind(), BackendKind::Vulkan);
    }

    #[test]
    fn adaptive_controller_is_scale_invariant_across_vram_capacities() {
        let mut ctrl_8g = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let mut ctrl_24g = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();

        for ratio in [0.55, 0.70, 0.85, 0.94, 0.80, 0.65] {
            let a = ctrl_8g.update(&snap(ratio, 8)).unwrap();
            let b = ctrl_24g.update(&snap(ratio, 24)).unwrap();
            assert_eq!(a.pressure_level, b.pressure_level);
            assert!((a.throttle_factor - b.throttle_factor).abs() < 1e-5);
            assert!((a.reported_budget_clamp_ratio - b.reported_budget_clamp_ratio).abs() < 1e-5);
        }
    }

    #[test]
    fn adaptive_controller_exhibits_bidirectional_hysteresis_and_full_recovery() {
        let cfg = AdaptiveBudgetConfig {
            ema_alpha: 0.5,
            enter_elevated_ratio: 0.82,
            exit_elevated_ratio: 0.74,
            enter_critical_ratio: 0.92,
            exit_critical_ratio: 0.85,
            hysteresis_dwell_frames: 4,
            min_reported_budget_scale: 0.65,
        };
        let mut ctrl = AdaptiveVramController::new(cfg).unwrap();

        // Start nominal at 60%
        let nom = ctrl.update(&snap(0.60, 8)).unwrap();
        assert_eq!(nom.pressure_level, PressureLevel::Nominal);
        assert_eq!(nom.throttle_factor, 0.0);
        assert_eq!(nom.reported_budget_clamp_ratio, 1.0);

        // External app pushes usage to 88% -> transitions into Elevated
        let mut elevated = nom;
        for _ in 0..4 {
            elevated = ctrl.update(&snap(0.88, 8)).unwrap();
        }
        assert_eq!(elevated.pressure_level, PressureLevel::Elevated);
        assert!(elevated.throttle_factor > 0.2);
        assert!(elevated.reported_budget_clamp_ratio < 1.0);

        // Minor dip to 78% (inside hysteresis band [0.74, 0.82]) stays Elevated without chatter
        for _ in 0..8 {
            let held = ctrl.update(&snap(0.78, 8)).unwrap();
            assert_eq!(held.pressure_level, PressureLevel::Elevated);
        }

        // Spike to 96% -> enters Critical
        let mut critical = elevated;
        for _ in 0..6 {
            critical = ctrl.update(&snap(0.96, 8)).unwrap();
        }
        assert_eq!(critical.pressure_level, PressureLevel::Critical);
        assert!((critical.throttle_factor - 1.0).abs() < 1e-3);

        // External app exits -> usage drops to 55%. Requires dwell frames before stepping down,
        // then smoothly recovers back to Nominal with full budget scale 1.0.
        let mut recovered = critical;
        for _ in 0..20 {
            recovered = ctrl.update(&snap(0.55, 8)).unwrap();
        }
        assert_eq!(recovered.pressure_level, PressureLevel::Nominal);
        assert_eq!(recovered.throttle_factor, 0.0);
        assert_eq!(recovered.reported_budget_clamp_ratio, 1.0);
    }

    #[test]
    fn rejects_zero_budget_snapshots() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let bad = MemoryBudgetSnapshot {
            used_bytes: 100,
            budget_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: 1,
        };
        assert!(ctrl.update(&bad).is_err());
        assert_eq!(bad.headroom_bytes(), 0);
        assert_eq!(bad.headroom_ratio(), 0.0);
        assert_eq!(bad.oversubscribed_bytes(), 100);
        assert!(!bad.is_oversubscribed());
        assert_eq!(bad.utilization_ratio(), 0.0);
    }

    #[test]
    fn adaptive_controller_handles_sudden_oversubscription_spike_on_frame_one() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let nominal = MemoryBudgetSnapshot {
            used_bytes: 4 * 1024 * 1024 * 1024,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 100,
        };
        let a0 = ctrl.update(&nominal).unwrap();
        assert_eq!(a0.pressure_level, PressureLevel::Nominal);
        assert_eq!(a0.throttle_factor, 0.0);

        // External 4K video / recording app pushes heapUsage > heapBudget immediately.
        let oversub = MemoryBudgetSnapshot {
            used_bytes: 9_600 * 1024 * 1024,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 4_800 * 1024 * 1024,
            timestamp_ns: 200,
        };
        assert!(oversub.is_oversubscribed());
        assert_eq!(oversub.headroom_bytes(), 0);
        assert_eq!(oversub.headroom_ratio(), 0.0);
        assert_eq!(oversub.oversubscribed_bytes(), 1_408 * 1024 * 1024);

        let a1 = ctrl.update(&oversub).unwrap();
        assert_eq!(a1.pressure_level, PressureLevel::Critical);
        assert_eq!(a1.throttle_factor, 1.0);
        assert_eq!(ctrl.emergency_trims(), 1);
        assert!((a1.reported_budget_clamp_ratio - 0.65).abs() < 1e-5);

        // External app exits: recovery must be dwell-guarded and smoothly rate-limited.
        let mut ts = 300u64;
        let mut prev_throttle = a1.throttle_factor;
        let mut max_drop = 0.0f32;
        let mut final_act = a1;
        for _ in 0..40 {
            ts += 100;
            let freed = MemoryBudgetSnapshot {
                used_bytes: 4 * 1024 * 1024 * 1024,
                budget_bytes: 8 * 1024 * 1024 * 1024,
                external_process_bytes: 0,
                timestamp_ns: ts,
            };
            final_act = ctrl.update(&freed).unwrap();
            let drop = prev_throttle - final_act.throttle_factor;
            if drop > max_drop {
                max_drop = drop;
            }
            prev_throttle = final_act.throttle_factor;
        }
        assert!(max_drop <= MAX_THROTTLE_RELEASE_PER_FRAME + 1e-5);
        assert_eq!(final_act.pressure_level, PressureLevel::Nominal);
        assert_eq!(final_act.throttle_factor, 0.0);
        assert_eq!(final_act.reported_budget_clamp_ratio, 1.0);
    }

    #[test]
    fn adaptive_controller_resists_sustained_oscillation_without_thrashing() {
        let cfg = AdaptiveBudgetConfig {
            ema_alpha: 0.4,
            enter_elevated_ratio: 0.82,
            exit_elevated_ratio: 0.74,
            enter_critical_ratio: 0.92,
            exit_critical_ratio: 0.85,
            hysteresis_dwell_frames: 6,
            min_reported_budget_scale: 0.65,
        };
        let mut ctrl = AdaptiveVramController::new(cfg).unwrap();
        let mut ts = 10u64;
        // Enter Elevated cleanly.
        for _ in 0..8 {
            ts += 16_000_000;
            let mut s = snap(0.86, 12);
            s.timestamp_ns = ts;
            let _ = ctrl.update(&s).unwrap();
        }
        assert_eq!(ctrl.pressure_level(), PressureLevel::Elevated);

        // Oscillate tightly across the nominal/elevated band boundary for 120 frames.
        let mut transitions = 0u32;
        let mut prev_level = ctrl.pressure_level();
        for i in 0..120 {
            ts += 16_000_000;
            let ratio = if i % 2 == 0 { 0.75 } else { 0.815 };
            let mut s = snap(ratio, 12);
            s.timestamp_ns = ts;
            let act = ctrl.update(&s).unwrap();
            if act.pressure_level != prev_level {
                transitions += 1;
                prev_level = act.pressure_level;
            }
        }
        assert_eq!(
            transitions, 0,
            "sustained borderline oscillation must never thrash pressure bands"
        );
        assert_eq!(ctrl.pressure_level(), PressureLevel::Elevated);
    }

    #[test]
    fn adaptive_controller_handles_timestamp_stalls_backwards_clocks_and_u64_max() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let s1 = MemoryBudgetSnapshot {
            used_bytes: u64::MAX,
            budget_bytes: u64::MAX,
            external_process_bytes: u64::MAX,
            timestamp_ns: 1_000,
        };
        let a1 = ctrl.update(&s1).unwrap();
        assert_eq!(s1.headroom_bytes(), 0);
        assert_eq!(s1.oversubscribed_bytes(), 0);
        assert!((s1.utilization_ratio() - 1.0).abs() < 1e-5);
        assert_eq!(a1.pressure_level, PressureLevel::Critical);
        assert!(a1.smoothed_utilization.is_finite());

        // Identical timestamp (stalled monotonic clock).
        let s_stall = MemoryBudgetSnapshot {
            used_bytes: u64::MAX,
            budget_bytes: 100,
            external_process_bytes: 0,
            timestamp_ns: 1_000,
        };
        assert_eq!(s_stall.oversubscribed_bytes(), u64::MAX - 100);
        assert_eq!(s_stall.utilization_ratio(), 2.0);
        let a2 = ctrl.update(&s_stall).unwrap();
        assert_eq!(a2.pressure_level, PressureLevel::Critical);
        assert_eq!(a2.throttle_factor, 1.0);
        assert_eq!(ctrl.timestamp_stalls(), 1);

        // Backwards timestamp (driver wall-clock glitch).
        let s_back = MemoryBudgetSnapshot {
            used_bytes: 50,
            budget_bytes: 100,
            external_process_bytes: 0,
            timestamp_ns: 500,
        };
        let a3 = ctrl.update(&s_back).unwrap();
        assert!(a3.smoothed_utilization.is_finite());
        assert_eq!(ctrl.monotonic_regressions(), 1);

        // Spurious zero budget leaves controller state intact (no panic, no reset).
        let s_zero = MemoryBudgetSnapshot {
            used_bytes: u64::MAX,
            budget_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        assert!(ctrl.update(&s_zero).is_err());
        assert_eq!(ctrl.pressure_level(), PressureLevel::Critical);
    }

    #[test]
    fn wave64_support_follows_subgroup_size_and_size_control() {
        let base = VulkanCapabilities {
            api_version_major: 1,
            api_version_minor: 3,
            descriptor_indexing: true,
            update_after_bind: true,
            partially_bound: true,
            runtime_descriptor_array: true,
            buffer_device_address: true,
            push_descriptor: true,
            timeline_semaphore: true,
            memory_budget: true,
            memory_priority: true,
            pageable_device_local_memory: true,
            ray_query: true,
            ray_tracing_pipeline: true,
            mesh_shader: true,
            task_shader: true,
            fragment_shading_rate: true,
            depth_bounds: true,
            sparse_binding: true,
            sparse_residency_buffer: true,
            sparse_residency_image_2d: true,
            subgroup_size_control: true,
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            push_constant_limit_bytes: 128,
        };
        // Fixed 32-lane device (e.g. NVIDIA): no Wave64.
        assert!(!base.supports_wave64());
        // RDNA under RADV: default 64, selectable 32..=64.
        let rdna = VulkanCapabilities {
            subgroup_size: 64,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            ..base
        };
        assert!(rdna.supports_wave64());
        // Default 32 but size control can request 64.
        let selectable = VulkanCapabilities {
            max_subgroup_size: 64,
            ..base
        };
        assert!(selectable.supports_wave64());
        // Range reaches 64 but the extension is unavailable: not usable.
        let no_ctrl = VulkanCapabilities {
            subgroup_size_control: false,
            max_subgroup_size: 64,
            ..base
        };
        assert!(!no_ctrl.supports_wave64());
    }

    #[test]
    fn adaptive_controller_never_reports_budget_below_usage_without_oversubscription() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let budget_gib = 8u64;
        // Sweep across high-utilization presets (85%..96% of OS budget, not oversubscribed)
        // like 720p -> 1080p -> 1440p -> 4K under heavy streamed VRAM load.
        for ratio in [0.85f64, 0.86, 0.88, 0.90, 0.93, 0.96] {
            let s = snap(ratio, budget_gib);
            for _ in 0..6 {
                let act = ctrl.update(&s).unwrap();
                let reported_budget =
                    ((s.budget_bytes as f64) * f64::from(act.reported_budget_clamp_ratio)) as u64;
                assert!(
                    reported_budget >= s.used_bytes,
                    "reported budget {reported_budget} dropped below used_bytes {} at util {ratio}",
                    s.used_bytes
                );
                assert!(
                    act.reported_budget_clamp_ratio >= 0.90,
                    "unexpected budget collapse ({}) at non-oversubscribed util {ratio}",
                    act.reported_budget_clamp_ratio
                );
            }
        }
        // Internal throttle still responds to high utilization so idle caches trim smoothly.
        let high_act = ctrl.update(&snap(0.95, budget_gib)).unwrap();
        assert!(high_act.throttle_factor > 0.5);

        // Immediate teardown to 3% utilization must restore reported_budget_clamp_ratio to 1.0
        // without leaving a stale depressed budget across subsequent queries.
        let teardown_act = ctrl.update(&snap(0.03, budget_gib)).unwrap();
        assert_eq!(teardown_act.reported_budget_clamp_ratio, 1.0);
    }

    #[test]
    fn adaptive_controller_recovers_after_budget_contraction_and_delayed_settle() {
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig {
            ema_alpha: 0.30,
            enter_elevated_ratio: 0.82,
            exit_elevated_ratio: 0.74,
            enter_critical_ratio: 0.92,
            exit_critical_ratio: 0.85,
            hysteresis_dwell_frames: 8,
            min_reported_budget_scale: 0.65,
        })
        .unwrap();

        let mib = 1024 * 1024u64;
        // Phase 1: Nominal baseline (~60% of 6921 MiB live budget, matching 8 GB hardware).
        for t in 0..10u64 {
            let act = ctrl
                .update(&MemoryBudgetSnapshot {
                    used_bytes: 4096 * mib,
                    budget_bytes: 6921 * mib,
                    external_process_bytes: 0,
                    timestamp_ns: (t + 1) * 1_000_000,
                })
                .unwrap();
            assert_eq!(act.pressure_level, PressureLevel::Nominal);
        }

        // Phase 2: External pressure reduces live budget (RADV/separate-FD accounting)
        // so utilization climbs to ~86% -> must enter Elevated.
        let mut entered = false;
        for t in 10..25u64 {
            let act = ctrl
                .update(&MemoryBudgetSnapshot {
                    used_bytes: 4096 * mib,
                    budget_bytes: 4760 * mib,
                    external_process_bytes: 0,
                    timestamp_ns: (t + 1) * 1_000_000,
                })
                .unwrap();
            if act.pressure_level != PressureLevel::Nominal {
                entered = true;
            }
        }
        assert!(
            entered,
            "controller must enter pressure when live budget contracts"
        );

        // Phase 3: Delayed driver reclamation (15 frames still elevated), then budget settles
        // to a slightly smaller live budget (6200 MiB) while streaming trims to ~60% (3720 MiB).
        for t in 25..40u64 {
            let _ = ctrl
                .update(&MemoryBudgetSnapshot {
                    used_bytes: 4096 * mib,
                    budget_bytes: 5000 * mib,
                    external_process_bytes: 0,
                    timestamp_ns: (t + 1) * 1_000_000,
                })
                .unwrap();
        }
        let mut recovered = false;
        for t in 40..70u64 {
            let act = ctrl
                .update(&MemoryBudgetSnapshot {
                    used_bytes: 3720 * mib,
                    budget_bytes: 6200 * mib,
                    external_process_bytes: 0,
                    timestamp_ns: (t + 1) * 1_000_000,
                })
                .unwrap();
            if act.pressure_level == PressureLevel::Nominal && act.throttle_factor == 0.0 {
                recovered = true;
                break;
            }
        }
        assert!(
            recovered,
            "controller must recover to Nominal with zero throttle after delayed settle"
        );
    }
}
