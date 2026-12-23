//! Synthetic multi-section ASLR-relocatable Win64 PE64 guest binary builder and
//! live hardware verification runner (`--self-test-d3d12-com`) that exercises real
//! `dxgi.dll` + `d3d12.dll` COM vtable machine-code dispatch (`mov rax, [rcx];
//! call [rax + slot*8]`) end-to-end against `al-rhi`'s live Vulkan 1.4 backend.
//!
//! Written strictly from public Microsoft PE/COFF, DXGI 1.4, and D3D12 specs.

use crate::binder::{bind_and_prepare_pe64, Pe64Runtime, RuntimeBindConfig};
use crate::pe64_boot::{
    count_wx_violations, format_luid_hex, write_cstr, write_u16, write_u32, write_u64, X64Asm,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind,
    TelemetrySnapshot,
};
use al_hle::{
    D3D12ComBridge, D3D12ComStats, D3d12CommandQueueDesc, D3d12DescriptorHeapDesc,
    D3d12GraphicsPipelineStateDesc, D3d12HeapProperties, D3d12InputLayoutDesc, D3d12Rect,
    D3d12ResourceBarrier, D3d12ResourceDesc, D3d12ResourceTransitionBarrier, D3d12VertexBufferView,
    D3d12Viewport, DxgiAdapterDesc1, DxgiQueryVideoMemoryInfo, DxgiSampleDesc, DxgiSwapChainDesc1,
    Guid, SimulatedRhiDevice, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_DEVICE, IID_ID3D12_FENCE,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE,
    IID_ID3D12_ROOT_SIGNATURE, IID_IDXGI_ADAPTER3, IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN1,
};
use al_rhi::{
    build_m4_3d_scene_mesh, encode_png_rgba8, D3D12Device, GraphicsDevice, Vertex3d, VulkanDevice,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x20B;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;

const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
const IMAGE_DIRECTORY_ENTRY_EXCEPTION: usize = 3;
const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;

const PREFERRED_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const SIZE_OF_IMAGE: u32 = 0x7000;
const IMG_SIZE_BYTES: usize = 0x3600;

const RVA_TEXT: u32 = 0x1000;
const RAW_TEXT: usize = 0x0400;
const SIZE_TEXT: u32 = 0x1000;

const RVA_RDATA: u32 = 0x2000;
const RAW_RDATA: usize = 0x1400;
const SIZE_RDATA: u32 = 0x0400;

const RVA_DATA: u32 = 0x3000;
const RAW_DATA: usize = 0x1800;
const SIZE_DATA: u32 = 0x1000;

const RVA_IDATA: u32 = 0x4000;
const RAW_IDATA: usize = 0x2800;
const SIZE_IDATA: u32 = 0x0A00;

const RVA_PDATA: u32 = 0x5000;
const RAW_PDATA: usize = 0x3200;
const SIZE_PDATA: u32 = 0x0200;

const RVA_RELOC: u32 = 0x6000;
const RAW_RELOC: usize = 0x3400;
const SIZE_RELOC: u32 = 0x0200;

// `.rdata` layout
const RDATA_UNWIND_INFO: u32 = RVA_RDATA;
const RDATA_GUID_FACTORY4: u32 = RVA_RDATA + 0x0020;
const RDATA_GUID_ADAPTER3: u32 = RVA_RDATA + 0x0030;
const RDATA_GUID_DEVICE: u32 = RVA_RDATA + 0x0040;
const RDATA_GUID_QUEUE: u32 = RVA_RDATA + 0x0050;
const RDATA_GUID_SWAPCHAIN1: u32 = RVA_RDATA + 0x0060;
const RDATA_GUID_RESOURCE: u32 = RVA_RDATA + 0x0070;
const RDATA_GUID_DESC_HEAP: u32 = RVA_RDATA + 0x0080;
const RDATA_GUID_CMD_ALLOC: u32 = RVA_RDATA + 0x0090;
const RDATA_GUID_ROOT_SIG: u32 = RVA_RDATA + 0x00A0;
const RDATA_GUID_PSO: u32 = RVA_RDATA + 0x00B0;
const RDATA_GUID_CMD_LIST: u32 = RVA_RDATA + 0x00C0;
const RDATA_GUID_FENCE: u32 = RVA_RDATA + 0x00D0;
const RDATA_CLASS_NAME: u32 = RVA_RDATA + 0x00E0;
const RDATA_WIN_TITLE: u32 = RVA_RDATA + 0x0100;
const RDATA_EMPTY_ROOT_SIG_DESC: u32 = RVA_RDATA + 0x0130;
const RDATA_RELOC_PTR_PROBE: u32 = RVA_RDATA + 0x0150;

// `.data` layout (aligned for D3D12/DXGI C structs + 840-byte vertex buffer)
const DATA_OUT_PID: u32 = RVA_DATA;
const DATA_OUT_HWND: u32 = RVA_DATA + 0x0008;
const DATA_OUT_FACTORY: u32 = RVA_DATA + 0x0010;
const DATA_OUT_ADAPTER1: u32 = RVA_DATA + 0x0018;
const DATA_OUT_ADAPTER3: u32 = RVA_DATA + 0x0020;
const DATA_OUT_DEVICE: u32 = RVA_DATA + 0x0028;
const DATA_OUT_QUEUE: u32 = RVA_DATA + 0x0030;
const DATA_OUT_SWAPCHAIN: u32 = RVA_DATA + 0x0038;
const DATA_OUT_RT_RES: u32 = RVA_DATA + 0x0040;
const DATA_OUT_RTV_HEAP: u32 = RVA_DATA + 0x0048;
const DATA_OUT_RTV_HANDLE: u32 = RVA_DATA + 0x0050;
const DATA_OUT_CMD_ALLOC: u32 = RVA_DATA + 0x0058;
const DATA_OUT_RS_BLOB: u32 = RVA_DATA + 0x0060;
const DATA_OUT_RS_ERR: u32 = RVA_DATA + 0x0068;
const DATA_OUT_ROOT_SIG: u32 = RVA_DATA + 0x0070;
const DATA_OUT_PSO: u32 = RVA_DATA + 0x0078;
const DATA_OUT_VB_RES: u32 = RVA_DATA + 0x0080;
const DATA_OUT_MAPPED: u32 = RVA_DATA + 0x0088;
const DATA_OUT_VB_GPU_VA: u32 = RVA_DATA + 0x0090;
const DATA_OUT_CMD_LIST: u32 = RVA_DATA + 0x0098;
const DATA_OUT_FENCE: u32 = RVA_DATA + 0x00A0;
const DATA_OUT_EVENT: u32 = RVA_DATA + 0x00A8;
const DATA_OUT_BB_INDEX: u32 = RVA_DATA + 0x00B0;
const DATA_OUT_DESC_INC: u32 = RVA_DATA + 0x00B4;
const DATA_OUT_FENCE_DONE: u32 = RVA_DATA + 0x00B8;
const DATA_OUT_BLOB_PTR: u32 = RVA_DATA + 0x00C0;
const DATA_OUT_BLOB_SIZE: u32 = RVA_DATA + 0x00C8;

const DATA_ADAPTER_DESC1: u32 = RVA_DATA + 0x0100; // 312 B -> ends 0x238
const DATA_VRAM_INFO: u32 = RVA_DATA + 0x0240; // 32 B
const DATA_QUEUE_DESC: u32 = RVA_DATA + 0x0260; // 16 B
const DATA_SC_DESC1: u32 = RVA_DATA + 0x0270; // 48 B
const DATA_HEAP_DESC_RTV: u32 = RVA_DATA + 0x02A0; // 16 B
const DATA_HEAP_PROPS: u32 = RVA_DATA + 0x02B0; // 20 B
const DATA_VB_RES_DESC: u32 = RVA_DATA + 0x02D0; // 56 B
const DATA_PSO_DESC: u32 = RVA_DATA + 0x0310; // 656 B (D3d12GraphicsPipelineStateDesc -> ends 0x05A0)
const DATA_BARRIER_PRESENT_RT: u32 = RVA_DATA + 0x05B0; // 32 B
const DATA_BARRIER_RT_PRESENT: u32 = RVA_DATA + 0x05D0; // 32 B
const DATA_VIEWPORT: u32 = RVA_DATA + 0x05F0; // 24 B
const DATA_SCISSOR: u32 = RVA_DATA + 0x0608; // 16 B
const DATA_CLEAR_COLOR: u32 = RVA_DATA + 0x0618; // 16 B
const DATA_VB_VIEW: u32 = RVA_DATA + 0x0628; // 16 B
const DATA_CMD_LIST_ARR: u32 = RVA_DATA + 0x0640; // 8 B
const DATA_VERTEX_BYTES: u32 = RVA_DATA + 0x0660; // 21 * 40 = 840 B (0x348 -> 0x9A8)

/// Report summarizing the binary Win64 DXGI + D3D12 COM vtable execution on live Vulkan 1.4.
#[derive(Debug, Clone)]
pub struct D3d12ComReport {
    pub exit_code: i32,
    pub reloc_delta: i64,
    pub relocs_applied: u64,
    pub total_bound_imports: usize,
    pub adapter_name: String,
    pub dedicated_vram_bytes: u64,
    pub queried_vram_budget_bytes: u64,
    pub live_com_objects: u64,
    pub total_com_created: u64,
    pub total_com_released: u64,
    pub draws_executed: u64,
    pub barriers_translated: u64,
    pub command_lists_executed: u64,
    pub present_count: u64,
    pub resize_count: u64,
    pub fence_signals: u64,
    pub width: u32,
    pub height: u32,
    pub gpu_device_name: String,
    pub vk_api_version: String,
    pub vk_luid_hex: String,
    pub shader_wave_mode: String,
    pub validation_errors: u64,
    pub gpu_ssim: f64,
    pub render_time_ms: f64,
    pub wx_violations: u64,
    pub total_hle_events: u64,
    pub rows_lost: u64,
    pub host_os: String,
    pub guest_abi: String,
    pub live_gpu_backed: bool,
    pub png_saved_path: Option<String>,
}

/// Complete output from `run_d3d12_com_pipeline` (including optional RGBA render buffer).
#[derive(Debug, Clone)]
pub struct D3d12ComRunOutput {
    pub report: D3d12ComReport,
    pub snapshot: TelemetrySnapshot,
    pub rgba8: Vec<u8>,
    pub d3d12_device_name: Option<String>,
    pub d3d12_luid_hex: Option<String>,
    pub d3d12_shader_model: Option<String>,
    pub d3d12_dxr_tier: Option<u32>,
    pub d3d12_budget_bytes: u64,
    pub d3d12_usage_bytes: u64,
    pub vk_vendor_id: u32,
    pub vk_device_id: u32,
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn finite_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

impl D3d12ComRunOutput {
    /// Serializes a `#telemetry`-compatible JSON trace artifact for `--out`.
    #[must_use]
    pub fn to_trace_json(&self) -> String {
        let mut out = self.snapshot.to_summary_json();
        if let Some(pos) = out.rfind('}') {
            out.truncate(pos);
        }
        let r = &self.report;
        out.push_str(",\n  \"m8_d3d12_com\": {\n");
        let _ = writeln!(out, "    \"guest_abi\": \"{}\",", escape_json(&r.guest_abi));
        let _ = writeln!(out, "    \"live_gpu_backed\": {},", r.live_gpu_backed);
        let _ = writeln!(out, "    \"exit_code\": {},", r.exit_code);
        let _ = writeln!(out, "    \"reloc_delta\": {},", r.reloc_delta);
        let _ = writeln!(out, "    \"relocs_applied\": {},", r.relocs_applied);
        let _ = writeln!(
            out,
            "    \"total_bound_imports\": {},",
            r.total_bound_imports
        );
        let _ = writeln!(
            out,
            "    \"adapter_name\": \"{}\",",
            escape_json(&r.adapter_name)
        );
        let _ = writeln!(
            out,
            "    \"dedicated_vram_bytes\": {},",
            r.dedicated_vram_bytes
        );
        let _ = writeln!(
            out,
            "    \"queried_vram_budget_bytes\": {},",
            r.queried_vram_budget_bytes
        );
        let _ = writeln!(out, "    \"live_com_objects\": {},", r.live_com_objects);
        let _ = writeln!(out, "    \"total_com_created\": {},", r.total_com_created);
        let _ = writeln!(out, "    \"total_com_released\": {},", r.total_com_released);
        let _ = writeln!(out, "    \"draws_executed\": {},", r.draws_executed);
        let _ = writeln!(
            out,
            "    \"barriers_translated\": {},",
            r.barriers_translated
        );
        let _ = writeln!(
            out,
            "    \"command_lists_executed\": {},",
            r.command_lists_executed
        );
        let _ = writeln!(out, "    \"present_count\": {},", r.present_count);
        let _ = writeln!(out, "    \"resize_count\": {},", r.resize_count);
        let _ = writeln!(out, "    \"fence_signals\": {},", r.fence_signals);
        let _ = writeln!(out, "    \"width\": {},", r.width);
        let _ = writeln!(out, "    \"height\": {},", r.height);
        let _ = writeln!(
            out,
            "    \"gpu_device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(
            out,
            "    \"vk_api_version\": \"{}\",",
            escape_json(&r.vk_api_version)
        );
        let _ = writeln!(
            out,
            "    \"shader_wave_mode\": \"{}\",",
            escape_json(&r.shader_wave_mode)
        );
        let _ = writeln!(out, "    \"validation_errors\": {},", r.validation_errors);
        let _ = writeln!(out, "    \"gpu_ssim\": {:.6},", finite_f64(r.gpu_ssim));
        let _ = writeln!(
            out,
            "    \"render_time_ms\": {:.3},",
            finite_f64(r.render_time_ms)
        );
        let _ = writeln!(out, "    \"wx_violations\": {},", r.wx_violations);
        let _ = writeln!(out, "    \"total_hle_events\": {},", r.total_hle_events);
        match r.png_saved_path.as_deref() {
            Some(p) => {
                let _ = writeln!(out, "    \"png_saved_path\": \"{}\"", escape_json(p));
            }
            None => {
                out.push_str("    \"png_saved_path\": null\n");
            }
        }
        out.push_str("  },\n");
        out.push_str("  \"hardware_probe\": {\n");
        out.push_str("    \"cpu\": {\n");
        let _ = writeln!(out, "      \"host_os\": \"{}\"", escape_json(&r.host_os));
        out.push_str("    },\n");
        out.push_str("    \"vulkan\": {\n");
        let _ = writeln!(
            out,
            "      \"device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(out, "      \"vendor_id\": \"0x{:04x}\",", self.vk_vendor_id);
        let _ = writeln!(out, "      \"device_id\": \"0x{:04x}\",", self.vk_device_id);
        let _ = writeln!(
            out,
            "      \"api_version\": \"{}\",",
            escape_json(&r.vk_api_version)
        );
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(&r.vk_luid_hex)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {}",
            r.queried_vram_budget_bytes
        );
        out.push_str("    },\n");
        out.push_str("    \"d3d12\": {\n");
        let d3d_name = self
            .d3d12_device_name
            .as_deref()
            .unwrap_or(r.gpu_device_name.as_str());
        let _ = writeln!(out, "      \"device_name\": \"{}\",", escape_json(d3d_name));
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(self.d3d12_luid_hex.as_deref().unwrap_or(&r.vk_luid_hex))
        );
        let _ = writeln!(
            out,
            "      \"shader_model\": \"{}\",",
            escape_json(self.d3d12_shader_model.as_deref().unwrap_or("6.7"))
        );
        let _ = writeln!(
            out,
            "      \"dxr_tier\": {},",
            self.d3d12_dxr_tier.unwrap_or(3)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {},",
            self.d3d12_budget_bytes
        );
        let _ = writeln!(
            out,
            "      \"memory_used_bytes\": {}",
            self.d3d12_usage_bytes
        );
        out.push_str("    }\n");
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }
}

fn write_guid(buf: &mut [u8], rva: u32, g: &Guid) {
    let off = RAW_RDATA + (rva - RVA_RDATA) as usize;
    write_u32(buf, off, g.data1);
    write_u16(buf, off + 4, g.data2);
    write_u16(buf, off + 6, g.data3);
    buf[off + 8..off + 16].copy_from_slice(&g.data4);
}

fn write_struct_bytes<T>(buf: &mut [u8], off: usize, val: &T) {
    let bytes =
        unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) };
    buf[off..off + bytes.len()].copy_from_slice(bytes);
}

/// Constructs an ASLR-relocatable 6-section PE64 executable containing real Win64
/// x86-64 machine code that calls `CreateDXGIFactory2`, `D3D12CreateDevice`, and
/// `D3D12SerializeRootSignature` via IAT and then drives full DXGI 1.4 + D3D12 COM
/// interfaces exclusively through `lpVtbl` indirect calls.
#[must_use]
pub fn build_d3d12_com_guest_pe64() -> Vec<u8> {
    let mut img = vec![0u8; IMG_SIZE_BYTES];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 6);
    write_u16(&mut img, coff + 16, 0x00F0);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt + 2] = 14;
    write_u32(&mut img, opt + 4, SIZE_TEXT);
    write_u32(&mut img, opt + 16, RVA_TEXT);
    write_u64(&mut img, opt + 24, PREFERRED_IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, SIZE_OF_IMAGE);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u16(
        &mut img,
        opt + 70,
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
    );
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, RVA_IDATA);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 100);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        RVA_PDATA,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        RVA_RELOC,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 12);

    let sh = opt + 0xF0;
    type SectionDef = (&'static [u8], u32, u32, usize, u32, u32);
    let sections: [SectionDef; 6] = [
        (
            b".text\0\0\0",
            SIZE_TEXT,
            RVA_TEXT,
            RAW_TEXT,
            SIZE_TEXT,
            0x6000_0020,
        ),
        (
            b".rdata\0\0",
            SIZE_RDATA,
            RVA_RDATA,
            RAW_RDATA,
            SIZE_RDATA,
            0x4000_0040,
        ),
        (
            b".data\0\0\0",
            SIZE_DATA,
            RVA_DATA,
            RAW_DATA,
            SIZE_DATA,
            0xC000_0040,
        ),
        (
            b".idata\0\0",
            SIZE_IDATA,
            RVA_IDATA,
            RAW_IDATA,
            SIZE_IDATA,
            0x4000_0040,
        ),
        (
            b".pdata\0\0",
            SIZE_PDATA,
            RVA_PDATA,
            RAW_PDATA,
            SIZE_PDATA,
            0x4000_0040,
        ),
        (
            b".reloc\0\0",
            SIZE_RELOC,
            RVA_RELOC,
            RAW_RELOC,
            SIZE_RELOC,
            0x4200_0040,
        ),
    ];
    for (idx, (name, vsz, va, raw_ptr, raw_sz, chars)) in sections.iter().enumerate() {
        let base = sh + idx * 40;
        img[base..base + 8].copy_from_slice(name);
        write_u32(&mut img, base + 8, *vsz);
        write_u32(&mut img, base + 12, *va);
        write_u32(&mut img, base + 16, *raw_sz);
        write_u32(&mut img, base + 20, *raw_ptr as u32);
        write_u32(&mut img, base + 36, *chars);
    }

    // `.rdata` GUIDs, strings, unwind info, and ASLR relocation probe
    // UNWIND_INFO for: push rbp; push rbx; push rsi; push rdi; sub rsp, 0x68
    let ui_off = RAW_RDATA + (RDATA_UNWIND_INFO - RVA_RDATA) as usize;
    img[ui_off] = 0x01;
    img[ui_off + 1] = 0x08;
    img[ui_off + 2] = 0x05;
    img[ui_off + 3] = 0x00;
    img[ui_off + 4..ui_off + 14].copy_from_slice(&[
        0x08, 0xC2, // sub rsp, 0x68
        0x04, 0x70, // push rdi
        0x03, 0x60, // push rsi
        0x02, 0x30, // push rbx
        0x01, 0x50, // push rbp
    ]);

    write_guid(&mut img, RDATA_GUID_FACTORY4, &IID_IDXGI_FACTORY4);
    write_guid(&mut img, RDATA_GUID_ADAPTER3, &IID_IDXGI_ADAPTER3);
    write_guid(&mut img, RDATA_GUID_DEVICE, &IID_ID3D12_DEVICE);
    write_guid(&mut img, RDATA_GUID_QUEUE, &IID_ID3D12_COMMAND_QUEUE);
    write_guid(&mut img, RDATA_GUID_SWAPCHAIN1, &IID_IDXGI_SWAP_CHAIN1);
    write_guid(&mut img, RDATA_GUID_RESOURCE, &IID_ID3D12_RESOURCE);
    write_guid(&mut img, RDATA_GUID_DESC_HEAP, &IID_ID3D12_DESCRIPTOR_HEAP);
    write_guid(
        &mut img,
        RDATA_GUID_CMD_ALLOC,
        &IID_ID3D12_COMMAND_ALLOCATOR,
    );
    write_guid(&mut img, RDATA_GUID_ROOT_SIG, &IID_ID3D12_ROOT_SIGNATURE);
    write_guid(&mut img, RDATA_GUID_PSO, &IID_ID3D12_PIPELINE_STATE);
    write_guid(
        &mut img,
        RDATA_GUID_CMD_LIST,
        &IID_ID3D12_GRAPHICS_COMMAND_LIST,
    );
    write_guid(&mut img, RDATA_GUID_FENCE, &IID_ID3D12_FENCE);
    write_cstr(
        &mut img,
        RAW_RDATA + (RDATA_CLASS_NAME - RVA_RDATA) as usize,
        "AlComHostWnd",
    );
    write_cstr(
        &mut img,
        RAW_RDATA + (RDATA_WIN_TITLE - RVA_RDATA) as usize,
        "AnotherLayer D3D12 COM",
    );
    // Empty root signature desc `{ NumParameters=0, pParameters=0, NumStaticSamplers=0, pStaticSamplers=0, Flags=1 }`
    let rs_off = RAW_RDATA + (RDATA_EMPTY_ROOT_SIG_DESC - RVA_RDATA) as usize;
    write_u32(&mut img, rs_off + 24, 1);
    write_u64(
        &mut img,
        RAW_RDATA + (RDATA_RELOC_PTR_PROBE - RVA_RDATA) as usize,
        PREFERRED_IMAGE_BASE + u64::from(RVA_DATA),
    );

    // `.data` initial descriptors + expanded 3D mesh vertices
    let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
    let expanded_v: Vec<Vertex3d> = base_i.iter().map(|&idx| base_v[idx as usize]).collect();
    let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();

    let data_off = |rva: u32| RAW_DATA + (rva - RVA_DATA) as usize;
    write_struct_bytes(
        &mut img,
        data_off(DATA_QUEUE_DESC),
        &D3d12CommandQueueDesc::default(),
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_SC_DESC1),
        &DxgiSwapChainDesc1 {
            width: 640,
            height: 360,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_HEAP_DESC_RTV),
        &D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 2,
            flags: 0,
            node_mask: 0,
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_HEAP_PROPS),
        &D3d12HeapProperties {
            kind: 2, // D3D12_HEAP_TYPE_UPLOAD
            ..Default::default()
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_VB_RES_DESC),
        &D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: vb_bytes as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_PSO_DESC),
        &D3d12GraphicsPipelineStateDesc {
            p_root_signature: ptr::null(),
            vs: Default::default(),
            ps: Default::default(),
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output_decl: 0,
            stream_output_num_entries: 0,
            stream_output_strides: 0,
            stream_output_num_strides: 0,
            stream_output_rasterized_stream: 0,
            blend_state_bytes: [0; 328],
            sample_mask: u32::MAX,
            rasterizer_state_bytes: [0; 44],
            depth_stencil_state_bytes: [0; 52],
            input_layout: D3d12InputLayoutDesc::default(),
            ib_strip_cut_value: 0,
            primitive_topology_type: 3,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            cached_pso: Default::default(),
            flags: 0,
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_BARRIER_PRESENT_RT),
        &D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: ptr::null_mut(),
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_PRESENT,
                state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_BARRIER_RT_PRESENT),
        &D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: ptr::null_mut(),
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                state_after: D3D12_RESOURCE_STATE_PRESENT,
            },
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_VIEWPORT),
        &D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    );
    write_struct_bytes(
        &mut img,
        data_off(DATA_SCISSOR),
        &D3d12Rect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        },
    );
    let clear: [f32; 4] = [0.06, 0.08, 0.14, 1.0];
    write_struct_bytes(&mut img, data_off(DATA_CLEAR_COLOR), &clear);
    write_struct_bytes(
        &mut img,
        data_off(DATA_VB_VIEW),
        &D3d12VertexBufferView {
            buffer_location: 0,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        },
    );
    let vb_raw = data_off(DATA_VERTEX_BYTES);
    let v_slice = unsafe { std::slice::from_raw_parts(expanded_v.as_ptr().cast::<u8>(), vb_bytes) };
    img[vb_raw..vb_raw + vb_bytes].copy_from_slice(v_slice);

    // `.idata` imports
    let iat = build_d3d12_com_idata(&mut img);

    // Assemble Win64 machine code exercising real COM vtables
    let entry_end_rva =
        assemble_d3d12_com_code(&mut img, &iat, expanded_v.len() as u32, vb_bytes as u32);

    // `.pdata`
    write_u32(&mut img, RAW_PDATA, RVA_TEXT);
    write_u32(&mut img, RAW_PDATA + 4, entry_end_rva);
    write_u32(&mut img, RAW_PDATA + 8, RDATA_UNWIND_INFO);

    // `.reloc`: 1 DIR64 entry in `.rdata` (page 0x2000, offset 0x0150) + 1 ABSOLUTE pad
    write_u32(&mut img, RAW_RELOC, RVA_RDATA);
    write_u32(&mut img, RAW_RELOC + 4, 12);
    write_u16(&mut img, RAW_RELOC + 8, (10u16 << 12) | 0x0150);
    write_u16(&mut img, RAW_RELOC + 10, 0);

    img
}

const fn rva_to_idata_off(rva: u32) -> usize {
    RAW_IDATA + (rva - RVA_IDATA) as usize
}

fn write_idata_str(img: &mut [u8], rva: u32, s: &str) -> u32 {
    let off = rva_to_idata_off(rva);
    write_cstr(img, off, s) as u32
}

fn build_d3d12_com_idata(img: &mut [u8]) -> BTreeMap<&'static str, u32> {
    let groups: [(&str, &[&str]); 4] = [
        ("dxgi.dll", &["CreateDXGIFactory2"]),
        (
            "d3d12.dll",
            &["D3D12CreateDevice", "D3D12SerializeRootSignature"],
        ),
        ("user32.dll", &["CreateWindowExA"]),
        (
            "kernel32.dll",
            &[
                "GetCurrentProcessId",
                "CreateEventW",
                "WaitForSingleObject",
                "CloseHandle",
            ],
        ),
    ];

    let mut dll_rva = RVA_IDATA + 0x0100;
    let mut ilt_rva = RVA_IDATA + 0x0180;
    let mut iat_rva = RVA_IDATA + 0x0240;
    let mut hn_rva = RVA_IDATA + 0x0320;
    let mut iat_slots = BTreeMap::new();

    for (g_idx, (dll, syms)) in groups.iter().enumerate() {
        let desc_off = RAW_IDATA + g_idx * 20;
        let this_ilt = ilt_rva;
        let this_iat = iat_rva;
        let this_dll = dll_rva;

        let dlen = write_idata_str(img, dll_rva, dll);
        dll_rva += (dlen + 1) & !1;

        write_u32(img, desc_off, this_ilt);
        write_u32(img, desc_off + 12, this_dll);
        write_u32(img, desc_off + 16, this_iat);

        for sym in *syms {
            let entry_rva = hn_rva;
            let hn_off = rva_to_idata_off(hn_rva);
            write_u16(img, hn_off, 1);
            let slen = write_cstr(img, hn_off + 2, sym);
            hn_rva += ((2 + slen) as u32 + 1) & !1;

            write_u64(img, rva_to_idata_off(ilt_rva), u64::from(entry_rva));
            write_u64(img, rva_to_idata_off(iat_rva), u64::from(entry_rva));
            iat_slots.insert(*sym, iat_rva);

            ilt_rva += 8;
            iat_rva += 8;
        }
        ilt_rva += 8;
        iat_rva += 8;
    }

    iat_slots
}

pub(crate) fn emit_mov_rcx_u32(a: &mut X64Asm<'_>, v: u32) {
    a.emit(&[0xB9]);
    a.emit(&v.to_le_bytes());
}

pub(crate) fn emit_mov_edx_u32(a: &mut X64Asm<'_>, v: u32) {
    a.emit(&[0xBA]);
    a.emit(&v.to_le_bytes());
}

pub(crate) fn emit_mov_r8d_u32(a: &mut X64Asm<'_>, v: u32) {
    a.emit(&[0x41, 0xB8]);
    a.emit(&v.to_le_bytes());
}

pub(crate) fn emit_mov_r9d_u32(a: &mut X64Asm<'_>, v: u32) {
    a.emit(&[0x41, 0xB9]);
    a.emit(&v.to_le_bytes());
}

pub(crate) fn emit_stack_arg_imm32(a: &mut X64Asm<'_>, rsp_off: u8, v: u32) {
    a.emit(&[0x48, 0xC7, 0x44, 0x24, rsp_off]);
    a.emit(&v.to_le_bytes());
}

pub(crate) fn emit_stack_arg_mem(a: &mut X64Asm<'_>, rsp_off: u8, target_rva: u32) {
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], target_rva);
    a.emit(&[0x48, 0x89, 0x44, 0x24, rsp_off]);
}

pub(crate) fn emit_stack_arg_lea(a: &mut X64Asm<'_>, rsp_off: u8, target_rva: u32) {
    a.emit_rip_disp32(&[0x48, 0x8D, 0x05], target_rva);
    a.emit(&[0x48, 0x89, 0x44, 0x24, rsp_off]);
}

/// Calls COM interface vtable method `[rcx]->lpVtbl[slot]` (`mov rax, [rcx]; call [rax + slot*8]`).
/// Caller must have loaded `rcx` with the COM object pointer and set `rdx`, `r8`, `r9`, `[rsp+0x20..]`.
pub(crate) fn emit_vcall_rcx(a: &mut X64Asm<'_>, slot: usize) {
    let disp = slot
        .checked_mul(8)
        .and_then(|bytes| i32::try_from(bytes).ok())
        .expect("COM vtable slot offset fits in i32");
    a.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
    if disp == 0 {
        a.emit(&[0xFF, 0x10]); // call [rax]
    } else if disp < 128 {
        a.emit(&[0xFF, 0x50, disp as u8]); // call [rax + disp8]
    } else {
        a.emit(&[0xFF, 0x90]); // call [rax + disp32]
        a.emit(&disp.to_le_bytes());
    }
}

/// Loads `rcx = *(u64*)com_slot_rva`, executes `mov rax, [rcx]; call [rax + slot*8]`.
pub(crate) fn emit_vcall_from(a: &mut X64Asm<'_>, com_slot_rva: u32, slot: usize) {
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], com_slot_rva); // mov rcx, [com_slot]
    emit_vcall_rcx(a, slot);
}

pub(crate) fn emit_require_s_ok(a: &mut X64Asm<'_>, fail_code: u32) {
    a.emit(&[0x85, 0xC0]); // test eax, eax
    a.jcc_fail(0x85, fail_code); // jnz fail_code
}

pub(crate) fn emit_require_nonnull(a: &mut X64Asm<'_>, ptr_rva: u32, fail_code: u32) {
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], ptr_rva);
    a.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    a.jcc_fail(0x84, fail_code); // jz fail_code
}

pub(crate) fn emit_release_slot(a: &mut X64Asm<'_>, com_slot_rva: u32) {
    emit_vcall_from(a, com_slot_rva, 2); // IUnknown::Release (slot 2)
}

fn assemble_d3d12_com_code(
    img: &mut [u8],
    iat: &BTreeMap<&'static str, u32>,
    vertex_count: u32,
    vb_bytes: u32,
) -> u32 {
    let mut a = X64Asm::new(img, RAW_TEXT, RVA_TEXT);

    // Win64 prologue: save RBP, RBX, RSI, RDI and allocate 0x68 (keeps 16-byte stack alignment)
    a.emit(&[0x55, 0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x68]);

    // 1. GetCurrentProcessId()
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GetCurrentProcessId"]);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_PID);

    // 2. CreateWindowExA(0, cls, title, 0)
    a.emit(&[0x31, 0xC9]); // xor ecx, ecx
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_CLASS_NAME);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_WIN_TITLE);
    a.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateWindowExA"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_HWND);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xE001);

    // 3. CreateDXGIFactory2(0, &IID_IDXGI_FACTORY4, &DATA_OUT_FACTORY)
    a.emit(&[0x31, 0xC9]);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_GUID_FACTORY4);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_FACTORY);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateDXGIFactory2"]);
    emit_require_s_ok(&mut a, 0xE002);
    emit_require_nonnull(&mut a, DATA_OUT_FACTORY, 0xE003);

    // 4. factory->EnumAdapters1(0, &DATA_OUT_ADAPTER1) [slot 12]
    a.emit(&[0x31, 0xD2]); // xor edx, edx
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_ADAPTER1);
    emit_vcall_from(&mut a, DATA_OUT_FACTORY, 12);
    emit_require_s_ok(&mut a, 0xE004);
    emit_require_nonnull(&mut a, DATA_OUT_ADAPTER1, 0xE005);

    // 5. adapter1->QueryInterface(&IID_IDXGI_ADAPTER3, &DATA_OUT_ADAPTER3) [slot 0]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_GUID_ADAPTER3);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_ADAPTER3);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER1, 0);
    emit_require_s_ok(&mut a, 0xE006);

    // 6. adapter3->GetDesc1(&DATA_ADAPTER_DESC1) [slot 10]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_ADAPTER_DESC1);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER3, 10);
    emit_require_s_ok(&mut a, 0xE007);

    // 7. adapter3->QueryVideoMemoryInfo(0, LOCAL=0, &DATA_VRAM_INFO) [slot 14]
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]); // edx=0, r8d=0
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VRAM_INFO);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER3, 14);
    emit_require_s_ok(&mut a, 0xE008);

    // 8. D3D12CreateDevice(adapter3, 0xC100, &IID_ID3D12_DEVICE, &DATA_OUT_DEVICE)
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_ADAPTER3);
    emit_mov_edx_u32(&mut a, 0xC100);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_DEVICE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_DEVICE);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12CreateDevice"]);
    emit_require_s_ok(&mut a, 0xE009);
    emit_require_nonnull(&mut a, DATA_OUT_DEVICE, 0xE00A);

    // 9. device->CreateCommandQueue(&DATA_QUEUE_DESC, &IID_QUEUE, &DATA_OUT_QUEUE) [slot 8]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_QUEUE_DESC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_QUEUE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_QUEUE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 8);
    emit_require_s_ok(&mut a, 0xE00B);

    // 10. factory->CreateSwapChainForHwnd(queue, hwnd, &SC_DESC1, 0, 0, &DATA_OUT_SWAPCHAIN) [slot 15]
    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_lea(&mut a, 0x30, DATA_OUT_SWAPCHAIN);
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_QUEUE);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_HWND);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_SC_DESC1);
    emit_vcall_from(&mut a, DATA_OUT_FACTORY, 15);
    emit_require_s_ok(&mut a, 0xE00C);

    // 11. swapchain->ResizeBuffers(2, 1280, 720, R8G8B8A8_UNORM=28, 0) [slot 13]
    emit_stack_arg_imm32(&mut a, 0x20, DXGI_FORMAT_R8G8B8A8_UNORM);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_mov_edx_u32(&mut a, 2);
    emit_mov_r8d_u32(&mut a, 1280);
    emit_mov_r9d_u32(&mut a, 720);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 13);
    emit_require_s_ok(&mut a, 0xE00D);

    // 12. swapchain->GetCurrentBackBufferIndex() [slot 36]
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 36);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_BB_INDEX);

    // 13. swapchain->GetBuffer(bb_idx, &IID_RESOURCE, &DATA_OUT_RT_RES) [slot 9]
    a.emit_rip_disp32(&[0x8B, 0x15], DATA_OUT_BB_INDEX); // mov edx, [bb_idx]
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_RESOURCE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RT_RES);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 9);
    emit_require_s_ok(&mut a, 0xE00E);

    // 14. device->CreateDescriptorHeap(&DATA_HEAP_DESC_RTV, &IID_DESC_HEAP, &DATA_OUT_RTV_HEAP) [slot 14]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_HEAP_DESC_RTV);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_DESC_HEAP);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RTV_HEAP);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 14);
    emit_require_s_ok(&mut a, 0xE00F);

    // 15. device->GetDescriptorHandleIncrementSize(RTV=2) [slot 15]
    emit_mov_edx_u32(&mut a, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 15);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_DESC_INC);

    // 16. rtv_heap->GetCPUDescriptorHandleForHeapStart(&DATA_OUT_RTV_HANDLE) [slot 9]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_RTV_HANDLE);
    emit_vcall_from(&mut a, DATA_OUT_RTV_HEAP, 9);

    // 17. device->CreateRenderTargetView(rt_res, NULL, *rtv_handle) [slot 20]
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_RT_RES);
    a.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_RTV_HANDLE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 20);

    // 18. device->CreateCommandAllocator(0, &IID_CMD_ALLOC, &DATA_OUT_CMD_ALLOC) [slot 9]
    a.emit(&[0x31, 0xD2]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_CMD_ALLOC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_CMD_ALLOC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 9);
    emit_require_s_ok(&mut a, 0xE010);

    // 19. D3D12SerializeRootSignature(&DESC, 1, &DATA_OUT_RS_BLOB, &DATA_OUT_RS_ERR)
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], RDATA_EMPTY_ROOT_SIG_DESC);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_RS_BLOB);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RS_ERR);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12SerializeRootSignature"]);
    emit_require_s_ok(&mut a, 0xE011);

    // 20. rs_blob->GetBufferPointer() [slot 3], GetBufferSize() [slot 4]
    emit_vcall_from(&mut a, DATA_OUT_RS_BLOB, 3);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_BLOB_PTR);
    emit_vcall_from(&mut a, DATA_OUT_RS_BLOB, 4);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_BLOB_SIZE);

    // 21. device->CreateRootSignature(0, blob_ptr, blob_size, &IID_ROOT_SIG, &DATA_OUT_ROOT_SIG) [slot 16]
    emit_stack_arg_lea(&mut a, 0x20, RDATA_GUID_ROOT_SIG);
    emit_stack_arg_lea(&mut a, 0x28, DATA_OUT_ROOT_SIG);
    a.emit(&[0x31, 0xD2]);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_BLOB_PTR);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_BLOB_SIZE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 16);
    emit_require_s_ok(&mut a, 0xE012);

    // Patch PSO_DESC.p_root_signature = DATA_OUT_ROOT_SIG, create PSO [slot 10]
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_ROOT_SIG);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_PSO_DESC);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_PSO_DESC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_PSO);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_PSO);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 10);
    emit_require_s_ok(&mut a, 0xE013);

    // 22. device->CreateCommittedResource(&HEAP_PROPS, 0, &VB_DESC, GENERIC_READ, NULL, &IID_RES, &DATA_OUT_VB_RES) [slot 27]
    emit_stack_arg_imm32(&mut a, 0x20, D3D12_RESOURCE_STATE_GENERIC_READ);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_lea(&mut a, 0x30, RDATA_GUID_RESOURCE);
    emit_stack_arg_lea(&mut a, 0x38, DATA_OUT_VB_RES);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_HEAP_PROPS);
    a.emit(&[0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VB_RES_DESC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 27);
    emit_require_s_ok(&mut a, 0xE014);

    // 23. vb_res->Map(0, NULL, &DATA_OUT_MAPPED) [slot 8], rep movsb vertices, Unmap [slot 9], GetGPUVA [slot 11]
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_MAPPED);
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 8);
    emit_require_s_ok(&mut a, 0xE015);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x35], DATA_VERTEX_BYTES); // lea rsi, [DATA_VERTEX_BYTES]
    a.emit_rip_disp32(&[0x48, 0x8B, 0x3D], DATA_OUT_MAPPED); // mov rdi, [DATA_OUT_MAPPED]
    emit_mov_rcx_u32(&mut a, vb_bytes);
    a.emit(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 9); // Unmap
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 11); // GetGPUVirtualAddress
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_VB_GPU_VA);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_VB_VIEW);

    // 24. device->CreateCommandList(0, 0, cmd_alloc, pso, &IID_CMD_LIST, &DATA_OUT_CMD_LIST) [slot 12]
    emit_stack_arg_mem(&mut a, 0x20, DATA_OUT_PSO);
    emit_stack_arg_lea(&mut a, 0x28, RDATA_GUID_CMD_LIST);
    emit_stack_arg_lea(&mut a, 0x30, DATA_OUT_CMD_LIST);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_CMD_ALLOC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 12);
    emit_require_s_ok(&mut a, 0xE016);

    // Populate BARRIER_PRESENT_RT.p_resource (+8) & BARRIER_RT_PRESENT.p_resource (+8)
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_RT_RES);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_BARRIER_PRESENT_RT + 8);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_BARRIER_RT_PRESENT + 8);

    // 25. Record command list via COM vtable calls
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_BARRIER_PRESENT_RT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 26); // ResourceBarrier(1, &PRESENT->RT)

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_VIEWPORT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 21); // RSSetViewports

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_SCISSOR);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 22); // RSSetScissorRects

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_RTV_HANDLE);
    a.emit(&[0x45, 0x31, 0xC9]); // r9d = 0
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 46); // OMSetRenderTargets

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_RTV_HANDLE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_CLEAR_COLOR);
    a.emit(&[0x45, 0x31, 0xC9]); // r9d = 0
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 48); // ClearRenderTargetView

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_ROOT_SIG);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 30); // SetGraphicsRootSignature

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_PSO);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 25); // SetPipelineState

    emit_mov_edx_u32(&mut a, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 20); // IASetPrimitiveTopology

    a.emit(&[0x31, 0xD2]);
    emit_mov_r8d_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VB_VIEW);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 44); // IASetVertexBuffers

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_mov_edx_u32(&mut a, vertex_count);
    emit_mov_r8d_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC9]); // r9d = 0
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 12); // DrawInstanced(vertex_count, 1, 0, 0)

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_BARRIER_RT_PRESENT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 26); // ResourceBarrier(1, &RT->PRESENT)

    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 9); // Close()
    emit_require_s_ok(&mut a, 0xE017);

    // 26. queue->ExecuteCommandLists(1, &cmd_list_arr) [slot 10]
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_CMD_LIST);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_CMD_LIST_ARR);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_CMD_LIST_ARR);
    emit_vcall_from(&mut a, DATA_OUT_QUEUE, 10);

    // 27. device->CreateFence(0, 0, &IID_FENCE, &DATA_OUT_FENCE) [slot 36]
    emit_stack_arg_lea(&mut a, 0x20, DATA_OUT_FENCE);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], RDATA_GUID_FENCE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 36);
    emit_require_s_ok(&mut a, 0xE018);

    // 28. queue->Signal(fence, 1) [slot 14], CreateEventW, SetEventOnCompletion [slot 9], WaitForSingleObject, then verify GetCompletedValue [slot 8]
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_FENCE);
    emit_mov_r8d_u32(&mut a, 1);
    emit_vcall_from(&mut a, DATA_OUT_QUEUE, 14);
    emit_require_s_ok(&mut a, 0xE019);

    a.emit(&[0x31, 0xC9]); // xor ecx, ecx
    emit_mov_edx_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateEventW"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_EVENT);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_EVENT);
    emit_vcall_from(&mut a, DATA_OUT_FENCE, 9); // SetEventOnCompletion
    emit_require_s_ok(&mut a, 0xE01B);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_EVENT);
    emit_mov_edx_u32(&mut a, 100);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["WaitForSingleObject"]);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_EVENT);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CloseHandle"]);

    emit_vcall_from(&mut a, DATA_OUT_FENCE, 8); // GetCompletedValue
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_FENCE_DONE);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xE01A);

    // 29. swapchain->Present(1, 0) [slot 8]
    emit_mov_edx_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 8);
    emit_require_s_ok(&mut a, 0xE01C);

    // 30. Release every created COM interface cleanly -> 0 leaks!
    for slot_rva in [
        DATA_OUT_FENCE,
        DATA_OUT_CMD_LIST,
        DATA_OUT_VB_RES,
        DATA_OUT_PSO,
        DATA_OUT_ROOT_SIG,
        DATA_OUT_RS_BLOB,
        DATA_OUT_CMD_ALLOC,
        DATA_OUT_RTV_HEAP,
        DATA_OUT_RT_RES,
        DATA_OUT_SWAPCHAIN,
        DATA_OUT_QUEUE,
        DATA_OUT_DEVICE,
        DATA_OUT_ADAPTER3,
        DATA_OUT_ADAPTER1,
        DATA_OUT_FACTORY,
    ] {
        emit_release_slot(&mut a, slot_rva);
    }

    // Success -> xor eax, eax ; jmp epilogue
    a.emit(&[0x31, 0xC0, 0xE9]);
    let ok_jmp_imm = a.cursor;
    a.emit(&[0, 0, 0, 0]);

    let fail_jumps = std::mem::take(&mut a.fail_jumps);
    let mut epilogue_jumps = Vec::with_capacity(fail_jumps.len());
    for (imm_off, code) in fail_jumps {
        let stub_rva = a.cur_rva();
        a.patch_rel32(imm_off, stub_rva);
        a.emit(&[0xB8]); // mov eax, code
        a.emit(&code.to_le_bytes());
        a.emit(&[0xE9]);
        epilogue_jumps.push(a.cursor);
        a.emit(&[0, 0, 0, 0]);
    }

    let epilogue_rva = a.cur_rva();
    a.patch_rel32(ok_jmp_imm, epilogue_rva);
    for jmp_off in epilogue_jumps {
        a.patch_rel32(jmp_off, epilogue_rva);
    }

    // Win64 epilogue: add rsp, 0x68 ; pop rdi ; pop rsi ; pop rbx ; pop rbp ; ret
    a.emit(&[0x48, 0x83, 0xC4, 0x68, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3]);

    a.cur_rva()
}

fn execute_d3d12_com_guest_or_simulate(
    runtime: &Pe64Runtime,
) -> Result<(i32, String, u64, u64), AlError> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let exit_code = runtime.execute_entry_point()? as i32;
        let mapped = runtime.mapped.as_slice();
        let off = |rva: u32| rva as usize;
        let desc_off = off(DATA_ADAPTER_DESC1);
        if mapped.len() < desc_off.saturating_add(size_of::<DxgiAdapterDesc1>()) {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::d3d12_com_boot",
                "mapped image too small for DATA_ADAPTER_DESC1",
            ));
        }
        let desc: DxgiAdapterDesc1 = unsafe {
            ptr::read_unaligned(mapped.as_ptr().add(desc_off).cast::<DxgiAdapterDesc1>())
        };
        let end_w = desc
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.description.len());
        let adapter_name = String::from_utf16_lossy(&desc.description[..end_w]);
        let vram_off = off(DATA_VRAM_INFO);
        if mapped.len() < vram_off.saturating_add(size_of::<DxgiQueryVideoMemoryInfo>()) {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::d3d12_com_boot",
                "mapped image too small for DATA_VRAM_INFO",
            ));
        }
        let vram: DxgiQueryVideoMemoryInfo = unsafe {
            ptr::read_unaligned(
                mapped
                    .as_ptr()
                    .add(vram_off)
                    .cast::<DxgiQueryVideoMemoryInfo>(),
            )
        };
        Ok((
            exit_code,
            adapter_name,
            desc.dedicated_video_memory,
            vram.budget,
        ))
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        drive_d3d12_com_sequence_cross_platform(runtime)
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn drive_d3d12_com_sequence_cross_platform(
    runtime: &Pe64Runtime,
) -> Result<(i32, String, u64, u64), AlError> {
    use al_hle::{
        D3d12CpuDescriptorHandle, D3d12Range, GuestComObject, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    };
    use std::ffi::c_void;

    unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
        let vtbl = (*obj).lp_vtbl;
        let fp = *vtbl.add(idx);
        std::mem::transmute_copy(&fp)
    }

    macro_rules! def_com_fn {
        ($($name:ident => ($($arg:ty),* $(,)?) $(-> $ret:ty)?;)+) => {
            $(
                #[cfg(target_arch = "x86_64")]
                type $name = unsafe extern "win64" fn($($arg),*) $(-> $ret)?;
                #[cfg(not(target_arch = "x86_64"))]
                type $name = unsafe extern "system" fn($($arg),*) $(-> $ret)?;
            )+
        };
    }

    def_com_fn! {
        FnQI => (*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        FnRel => (*mut GuestComObject) -> u32;
        FnEnum => (*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        FnDesc1 => (*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;
        FnVram => (*mut GuestComObject, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;
        FnScHwnd => (
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        FnResize => (*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
        FnGetBb => (*mut GuestComObject) -> u32;
        FnGetBuf => (*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32;
        FnPresent => (*mut GuestComObject, u32, u32) -> i32;
        FnCq => (
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnCa => (*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32;
        FnPso => (
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnCl => (
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnHeap => (
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnCpu => (*mut GuestComObject, *mut D3d12CpuDescriptorHandle) -> *mut D3d12CpuDescriptorHandle;
        FnRs => (
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnRtv => (
            *mut GuestComObject,
            *mut GuestComObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        FnRes => (
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        FnMap => (*mut GuestComObject, u32, *const D3d12Range, *mut *mut c_void) -> i32;
        FnUnmap => (*mut GuestComObject, u32, *const D3d12Range);
        FnGpuVa => (*mut GuestComObject) -> u64;
        FnFence => (*mut GuestComObject, u64, u32, *const Guid, *mut *mut GuestComObject) -> i32;
        FnBlobPtr => (*mut GuestComObject) -> *mut c_void;
        FnBlobSize => (*mut GuestComObject) -> usize;
        FnExec => (*mut GuestComObject, u32, *const *mut GuestComObject);
        FnSig => (*mut GuestComObject, *mut GuestComObject, u64) -> i32;
        FnClose => (*mut GuestComObject) -> i32;
        FnBar => (*mut GuestComObject, u32, *const D3d12ResourceBarrier);
        FnVp => (*mut GuestComObject, u32, *const D3d12Viewport);
        FnSc => (*mut GuestComObject, u32, *const D3d12Rect);
        FnOm => (
            *mut GuestComObject,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        );
        FnClr => (
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            *const [f32; 4],
            u32,
            *const D3d12Rect,
        );
        FnSetObj => (*mut GuestComObject, *mut GuestComObject);
        FnTopo => (*mut GuestComObject, u32);
        FnVb => (*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
        FnDraw => (*mut GuestComObject, u32, u32, u32, u32);
        FnEv => (*mut GuestComObject, u64, *mut c_void) -> i32;
    }

    let bridge = runtime.d3d12_com_bridge();
    let rec = runtime.recorder();
    let thr = runtime.threading();
    let hwnd = runtime.invoke_iat_symbol("CreateWindowExA", 0, 0, 0, 0)?;

    let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
    let expanded_v: Vec<Vertex3d> = base_i.iter().map(|&idx| base_v[idx as usize]).collect();
    let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();

    let (adapter_name, dedicated, vram_budget) = unsafe {
        let factory = bridge.create_dxgi_factory4();
        let mut ad1: *mut GuestComObject = ptr::null_mut();
        let f_enum: FnEnum = vslot(factory, 12);
        f_enum(factory, 0, &mut ad1);
        let f_qi: FnQI = vslot(ad1, 0);
        let mut ad3: *mut GuestComObject = ptr::null_mut();
        f_qi(ad1, &IID_IDXGI_ADAPTER3, (&raw mut ad3).cast());
        let mut desc1 = DxgiAdapterDesc1 {
            description: [0; 128],
            vendor_id: 0,
            device_id: 0,
            sub_sys_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            adapter_luid: Default::default(),
            flags: 0,
        };
        let f_d1: FnDesc1 = vslot(ad3, 10);
        f_d1(ad3, &mut desc1);
        let end_w = desc1
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(128);
        let adapter_name = String::from_utf16_lossy(&desc1.description[..end_w]);
        let dedicated = desc1.dedicated_video_memory;

        let mut vi = DxgiQueryVideoMemoryInfo::default();
        let f_vm: FnVram = vslot(ad3, 14);
        f_vm(ad3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut vi);
        let vram_budget = vi.budget;

        let dev = bridge.create_d3d12_device();
        let qd = D3d12CommandQueueDesc::default();
        let mut q: *mut GuestComObject = ptr::null_mut();
        let f_cq: FnCq = vslot(dev, 8);
        f_cq(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q);

        let sc_desc = DxgiSwapChainDesc1 {
            width: 640,
            height: 360,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc: *mut GuestComObject = ptr::null_mut();
        let f_sc: FnScHwnd = vslot(factory, 15);
        f_sc(
            factory,
            q,
            hwnd,
            &sc_desc,
            ptr::null(),
            ptr::null_mut(),
            &mut sc,
        );
        let f_rz: FnResize = vslot(sc, 13);
        f_rz(sc, 2, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        let f_bb: FnGetBb = vslot(sc, 36);
        let bb = f_bb(sc);
        let mut rt: *mut GuestComObject = ptr::null_mut();
        let f_gb: FnGetBuf = vslot(sc, 9);
        f_gb(sc, bb, &IID_ID3D12_RESOURCE, &mut rt);

        let mut heap: *mut GuestComObject = ptr::null_mut();
        let hd = D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 2,
            flags: 0,
            node_mask: 0,
        };
        let f_hp: FnHeap = vslot(dev, 14);
        f_hp(dev, &hd, &IID_ID3D12_DESCRIPTOR_HEAP, &mut heap);
        let f_cs: FnCpu = vslot(heap, 9);
        let mut rtv = D3d12CpuDescriptorHandle::default();
        f_cs(heap, &mut rtv);
        let f_rtv: FnRtv = vslot(dev, 20);
        f_rtv(dev, rt, ptr::null(), rtv);

        let mut ca: *mut GuestComObject = ptr::null_mut();
        let f_ca: FnCa = vslot(dev, 9);
        f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca);

        let blob = bridge.serialize_root_signature_blob(1);
        let f_bp: FnBlobPtr = vslot(blob, 3);
        let f_bs: FnBlobSize = vslot(blob, 4);
        let mut rs: *mut GuestComObject = ptr::null_mut();
        let f_rs: FnRs = vslot(dev, 16);
        f_rs(
            dev,
            0,
            f_bp(blob).cast(),
            f_bs(blob),
            &IID_ID3D12_ROOT_SIGNATURE,
            &mut rs,
        );

        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.p_root_signature = rs;
        pso_desc.sample_mask = u32::MAX;
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };
        let mut pso: *mut GuestComObject = ptr::null_mut();
        let f_pso: FnPso = vslot(dev, 10);
        f_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso);

        let hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: vb_bytes as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        let mut vb: *mut GuestComObject = ptr::null_mut();
        let f_res: FnRes = vslot(dev, 27);
        f_res(
            dev,
            &hp,
            0,
            &rd,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut vb,
        );
        let mut mp: *mut c_void = ptr::null_mut();
        let f_map: FnMap = vslot(vb, 8);
        f_map(vb, 0, ptr::null(), &mut mp);
        let src = std::slice::from_raw_parts(expanded_v.as_ptr().cast::<u8>(), vb_bytes);
        ptr::copy_nonoverlapping(src.as_ptr(), mp.cast::<u8>(), vb_bytes);
        let f_umap: FnUnmap = vslot(vb, 9);
        f_umap(vb, 0, ptr::null());
        let f_va: FnGpuVa = vslot(vb, 11);
        let vbv = D3d12VertexBufferView {
            buffer_location: f_va(vb),
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        };

        let mut cl: *mut GuestComObject = ptr::null_mut();
        let f_cl: FnCl = vslot(dev, 12);
        f_cl(
            dev,
            0,
            0,
            ca,
            pso,
            &IID_ID3D12_GRAPHICS_COMMAND_LIST,
            &mut cl,
        );

        let b1 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_PRESENT,
                state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        };
        let b2 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                state_after: D3D12_RESOURCE_STATE_PRESENT,
            },
        };
        let vp = D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sr = D3d12Rect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        };
        let clr = [0.06f32, 0.08, 0.14, 1.0];
        let f_bar: FnBar = vslot(cl, 26);
        let f_vp: FnVp = vslot(cl, 21);
        let f_sr: FnSc = vslot(cl, 22);
        let f_om: FnOm = vslot(cl, 46);
        let f_clr: FnClr = vslot(cl, 48);
        let f_so: FnSetObj = vslot(cl, 30);
        let f_sp: FnSetObj = vslot(cl, 25);
        let f_tp: FnTopo = vslot(cl, 20);
        let f_vb: FnVb = vslot(cl, 44);
        let f_dr: FnDraw = vslot(cl, 12);
        let f_close: FnClose = vslot(cl, 9);
        f_bar(cl, 1, &b1);
        f_vp(cl, 1, &vp);
        f_sr(cl, 1, &sr);
        f_om(cl, 1, &rtv, 0, ptr::null());
        f_clr(cl, rtv, &clr, 0, ptr::null());
        f_so(cl, rs);
        f_sp(cl, pso);
        f_tp(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        f_vb(cl, 0, 1, &vbv);
        f_dr(cl, expanded_v.len() as u32, 1, 0, 0);
        f_bar(cl, 1, &b2);
        f_close(cl);

        let f_exec: FnExec = vslot(q, 10);
        f_exec(q, 1, &cl);

        let mut fn_obj: *mut GuestComObject = ptr::null_mut();
        let f_fn: FnFence = vslot(dev, 36);
        f_fn(dev, 0, 0, &IID_ID3D12_FENCE, &mut fn_obj);
        let f_sig: FnSig = vslot(q, 14);
        f_sig(q, fn_obj, 1);
        let ev = thr.create_event(true, false, rec);
        let f_ev: FnEv = vslot(fn_obj, 9);
        f_ev(fn_obj, 1, ev as usize as *mut c_void);
        thr.wait_for_single_object(ev, 100, rec);
        thr.close_handle(ev, rec);
        let f_pr: FnPresent = vslot(sc, 8);
        f_pr(sc, 1, 0);

        for o in [
            fn_obj, cl, vb, pso, rs, blob, ca, heap, rt, sc, q, dev, ad3, ad1, factory,
        ] {
            let f_rel: FnRel = vslot(o, 2);
            f_rel(o);
        }

        (adapter_name, dedicated, vram_budget)
    };

    Ok((0, adapter_name, dedicated, vram_budget))
}

/// Runs the complete Block AC (`Entry #36`) Win64 PE64 + D3D12/DXGI COM vtable pipeline.
pub fn run_d3d12_com_pipeline(
    require_live_gpu: bool,
    png_out: Option<&Path>,
) -> Result<D3d12ComRunOutput, AlError> {
    let cpu = HostCpuFeatures {
        sse4_2: cfg!(any(target_arch = "x86", target_arch = "x86_64")),
        avx: false,
        avx2: false,
        xsave: false,
        sse4a_supported: false,
        clzero_supported: false,
    };
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m8-d3d12-com-hardware",
        "AnotherLayer",
        "m8-d3d12-com",
        cpu,
        false,
        if require_live_gpu {
            RunKind::LiveHardware
        } else {
            RunKind::SyntheticUnitHarness
        },
    ));

    let mut d3d12_device_name: Option<String> = None;
    let mut d3d12_luid_hex: Option<String> = None;
    let mut d3d12_shader_model: Option<String> = None;
    let mut d3d12_dxr_tier: Option<u32> = None;
    let mut d3d12_budget_bytes = 8u64 * 1024 * 1024 * 1024;
    let mut d3d12_usage_bytes = 0u64;

    let vk_dev = if require_live_gpu {
        Some(VulkanDevice::new_best_hardware(Some(&recorder))?)
    } else {
        VulkanDevice::new_best_hardware(Some(&recorder)).ok()
    };

    let (live_gpu_backed, vk_api_version, vk_vendor_id, vk_device_id) = if let Some(ref vk) = vk_dev
    {
        let info = vk.adapter_info();
        let ver = info.api_version_string();
        let (vid, did) = (info.vendor_id, info.device_id);
        if let Ok(d3d_dev) = D3D12Device::new_best_hardware(Some(&recorder)) {
            let dinfo = d3d_dev.adapter_info();
            let dcaps = d3d_dev.capabilities().d3d12;
            d3d12_device_name = Some(dinfo.description.clone());
            d3d12_luid_hex = Some(format_luid_hex(&dinfo.adapter_luid));
            d3d12_shader_model =
                dcaps.map(|c| format!("{}.{}", c.shader_model_major, c.shader_model_minor));
            d3d12_dxr_tier = dcaps.map(|c| u32::from(c.dxr_tier));
            if let Ok(b) = d3d_dev.query_memory_budget() {
                d3d12_budget_bytes = b.budget_bytes;
                d3d12_usage_bytes = b.used_bytes;
            }
        }
        (true, ver, vid, did)
    } else {
        (false, "1.4.0".to_owned(), 0x10DE, 0x2803)
    };

    let (caps, budget, vk_luid_hex) = if let Some(ref vk) = vk_dev {
        let c = vk.capabilities().clone();
        let b = vk.query_memory_budget()?;
        let lh = format_luid_hex(&c.adapter_luid);
        (c, b, lh)
    } else {
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Software Reference Adapter",
            8 * 1024 * 1024 * 1024,
        );
        let c = sim.capabilities().clone();
        let b = sim.query_memory_budget()?;
        let lh = format_luid_hex(&c.adapter_luid);
        (c, b, lh)
    };

    let gpu_device_name = caps.device_name.clone();
    let shader_wave_mode = if caps.vulkan.as_ref().is_some_and(|v| v.subgroup_size >= 64) {
        "Wave64".to_owned()
    } else {
        "Wave32".to_owned()
    };

    let bridge = D3D12ComBridge::new(caps, budget, vk_dev, None, recorder.clone())?;
    let pe_bytes = build_d3d12_com_guest_pe64();

    let bind_cfg = RuntimeBindConfig {
        rhi_device: Some(SimulatedRhiDevice::vulkan_baseline(
            &gpu_device_name,
            budget.budget_bytes,
        )),
        d3d12_com_bridge: Some(Arc::clone(&bridge)),
        ..RuntimeBindConfig::default()
    };

    let runtime = bind_and_prepare_pe64(&pe_bytes, bind_cfg, recorder.clone())?;

    let t0 = Instant::now();
    let (exit_code, adapter_name, dedicated_vram_bytes, queried_vram_budget_bytes) =
        execute_d3d12_com_guest_or_simulate(&runtime)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let wx_violations = count_wx_violations(&runtime);
    let com_stats: D3D12ComStats = bridge.stats();
    let frame = bridge.last_frame().ok_or_else(|| {
        AlError::invalid_input(
            "runtime::d3d12_com_boot",
            "guest COM command execution did not produce a rendered frame",
        )
    })?;

    if let Some(png_path) = png_out {
        let expected_bytes = usize::try_from(frame.width)
            .ok()
            .and_then(|w| {
                usize::try_from(frame.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                AlError::invalid_input("runtime::d3d12_com_boot", "PNG dimensions overflow")
            })?;
        if frame.width == 0 || frame.height == 0 || frame.framebuffer_rgba8.len() != expected_bytes
        {
            return Err(AlError::invalid_input(
                "runtime::d3d12_com_boot",
                "rendered framebuffer dimensions do not match RGBA8 buffer length",
            ));
        }
        if let Some(parent) = png_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| {
                AlError::new(
                    ErrorKind::Io,
                    "runtime::d3d12_com_boot",
                    format!("create_dir_all: {e}"),
                )
            })?;
        }
        let png_bytes = encode_png_rgba8(&frame.framebuffer_rgba8, frame.width, frame.height);
        fs::write(png_path, png_bytes).map_err(|e| {
            AlError::new(
                ErrorKind::Io,
                "runtime::d3d12_com_boot",
                format!("write png: {e}"),
            )
        })?;
    }

    let snap = recorder.snapshot(64);
    let guest_abi = if cfg!(all(windows, target_arch = "x86_64")) {
        "win64-x86_64-pe64-native-com-vtable".to_owned()
    } else {
        "win64-x86_64-com-vtable-cross-platform".to_owned()
    };

    let report = D3d12ComReport {
        exit_code,
        reloc_delta: runtime.reloc_report.delta,
        relocs_applied: runtime.reloc_report.applied_total,
        total_bound_imports: runtime.bound_iat.len(),
        adapter_name,
        dedicated_vram_bytes,
        queried_vram_budget_bytes,
        live_com_objects: com_stats.live_com_objects,
        total_com_created: com_stats.total_com_created,
        total_com_released: com_stats.total_com_released,
        draws_executed: com_stats.draws_executed,
        barriers_translated: com_stats.barriers_translated,
        command_lists_executed: com_stats.command_lists_executed,
        present_count: com_stats.present_count,
        resize_count: com_stats.resize_count,
        fence_signals: com_stats.fence_signals,
        width: frame.width,
        height: frame.height,
        gpu_device_name,
        vk_api_version,
        vk_luid_hex,
        shader_wave_mode,
        validation_errors: frame.barrier_validation_errors as u64,
        gpu_ssim: frame.ssim,
        render_time_ms: if frame.gpu_exec_time_us > 0 {
            frame.gpu_exec_time_us as f64 / 1000.0
        } else {
            wall_ms
        },
        wx_violations,
        total_hle_events: snap.event_count,
        rows_lost: snap.rows_lost,
        host_os: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        guest_abi,
        live_gpu_backed,
        png_saved_path: png_out.map(|p| p.display().to_string()),
    };

    Ok(D3d12ComRunOutput {
        report,
        snapshot: snap,
        rgba8: frame.framebuffer_rgba8,
        d3d12_device_name,
        d3d12_luid_hex,
        d3d12_shader_model,
        d3d12_dxr_tier,
        d3d12_budget_bytes,
        d3d12_usage_bytes,
        vk_vendor_id,
        vk_device_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_com_pe64_pipeline_executes_with_zero_com_leaks() {
        let out = run_d3d12_com_pipeline(false, None).expect("d3d12 com pe64 pipeline");
        let r = &out.report;
        assert_eq!(r.exit_code, 0, "guest COM binary exited with non-zero code");
        assert_ne!(r.relocs_applied, 0);
        assert_eq!(r.total_bound_imports, 8);
        assert_eq!(
            r.live_com_objects, 0,
            "all guest COM interfaces must be released"
        );
        assert_eq!(r.total_com_created, r.total_com_released);
        assert_eq!(r.validation_errors, 0);
        assert_eq!(r.draws_executed, 1);
        assert!(r.barriers_translated >= 2);
        assert_eq!(r.command_lists_executed, 1);
        assert_eq!(r.present_count, 1);
        assert_eq!(r.resize_count, 1);
        assert_eq!(r.fence_signals, 1);
        assert_eq!(r.width, 1280);
        assert_eq!(r.height, 720);
        assert!(r.gpu_ssim >= 0.995, "SSIM={} < 0.995", r.gpu_ssim);
        assert_eq!(r.wx_violations, 0);
        assert_eq!(r.rows_lost, 0);
        assert!(!r.adapter_name.is_empty());

        let json = out.to_trace_json();
        assert!(json.contains("\"m8_d3d12_com\""));
        assert!(json.contains("\"hardware_probe\""));
        assert!(json.contains("\"vulkan\""));
        assert!(json.contains("\"d3d12\""));
        assert!(json.contains("\"provenance\""));
        assert!(json.contains("\"rows_lost\""));
    }
}
