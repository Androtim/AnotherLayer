//! Binary serialization and validation codecs for `ID3D12PipelineState::GetCachedBlob`
//! (`ALPB`) and `ID3D12PipelineLibrary` (`ALPL`), backed by SHA-256 integrity checks and
//! adapter/driver compatibility tagging matching Direct3D 12 cache semantics.

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12pipelinelibrary

use al_core::sha256;
use al_rhi::d3d12_vk_exec::{D3d12ExecInputElement, D3d12ExecShaderBindingSpec};
use std::collections::BTreeMap;

/// File magic for serialized individual PSO blobs (`GetCachedBlob` / `D3D12_CACHED_PIPELINE_STATE`).
pub const ALPB_MAGIC: [u8; 4] = *b"ALPB";
/// File magic for serialized `ID3D12PipelineLibrary` archives.
pub const ALPL_MAGIC: [u8; 4] = *b"ALPL";
/// Current binary format version for both `ALPB` and `ALPL`.
pub const PIPELINE_BLOB_VERSION: u32 = 2;

pub const HRESULT_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const D3D12_ERROR_ADAPTER_NOT_FOUND: i32 = 0x887E_0001u32 as i32;
pub const D3D12_ERROR_DRIVER_VERSION_MISMATCH: i32 = 0x887E_0002u32 as i32;

const TRAILER_SHA256_BYTES: usize = 32;
/// Maximum accepted serialized PSO blob or library archive size (64 MiB).
pub const MAX_PSO_BLOB_BYTES: usize = 64 * 1024 * 1024;
/// Maximum UTF-8 string length (compiler tag, semantic name, or pipeline key).
pub const MAX_PSO_STRING_BYTES: usize = 4_096;
/// Maximum SPIR-V words per shader stage (4 MiB).
pub const MAX_SPIRV_WORDS: usize = 1_048_576;
/// Maximum shader resource bindings per cached PSO.
pub const MAX_PSO_BINDINGS: usize = 4_096;
/// Maximum vertex-shader input declarations per cached PSO.
pub const MAX_PSO_VS_INPUTS: usize = 256;
/// Maximum D3D12 input layout elements per cached PSO.
pub const MAX_PSO_INPUT_ELEMENTS: usize = 256;
/// Maximum named PSO entries in a single `ALPL` pipeline library archive.
pub const MAX_PIPELINE_LIBRARY_ENTRIES: usize = 16_384;

/// Device & shader compiler identity embedded in every serialized PSO blob and library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub compiler_tag: String,
}

/// Portable serialized pipeline state payload stored inside `ALPB` / `ALPL`.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedPsoPayload {
    pub is_compute: bool,
    pub desc_hash: u64,
    pub vs_spirv: Option<Vec<u32>>,
    pub gs_spirv: Option<Vec<u32>>,
    pub as_spirv: Option<Vec<u32>>,
    pub ms_spirv: Option<Vec<u32>>,
    pub ps_spirv: Option<Vec<u32>>,
    pub cs_spirv: Option<Vec<u32>>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
    pub vs_inputs: Vec<(String, u32, u32)>,
    pub input_elements: Vec<D3d12ExecInputElement>,
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_ccw: bool,
    pub depth_bias: i32,
    pub slope_scaled_depth_bias: f32,
    pub depth_enable: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub depth_bounds_test_enable: bool,
    pub blend_enable: [bool; 8],
    pub src_blend: [u32; 8],
    pub dst_blend: [u32; 8],
    pub blend_op: [u32; 8],
    pub src_blend_alpha: [u32; 8],
    pub dst_blend_alpha: [u32; 8],
    pub blend_op_alpha: [u32; 8],
    pub write_mask: [u8; 8],
    pub num_rts: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_opt_words(out: &mut Vec<u8>, words: Option<&[u32]>) {
    match words {
        None => out.push(0),
        Some(w) => {
            out.push(1);
            out.extend_from_slice(&(w.len() as u32).to_le_bytes());
            for &word in w {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
}

fn push_identity_header(out: &mut Vec<u8>, magic: [u8; 4], id: &PipelineCacheIdentity) {
    out.extend_from_slice(&magic);
    out.extend_from_slice(&PIPELINE_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(&id.vendor_id.to_le_bytes());
    out.extend_from_slice(&id.device_id.to_le_bytes());
    out.extend_from_slice(&id.driver_version.to_le_bytes());
    push_str(out, &id.compiler_tag);
}

fn finalize_with_sha256(mut out: Vec<u8>) -> Vec<u8> {
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], i32> {
        let end = self.pos.checked_add(len).ok_or(HRESULT_INVALIDARG)?;
        if end > self.bytes.len() {
            return Err(HRESULT_INVALIDARG);
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, i32> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, i32> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(HRESULT_INVALIDARG),
        }
    }

    fn u32(&mut self) -> Result<u32, i32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, i32> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, i32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn string(&mut self) -> Result<String, i32> {
        let len = self.u32()? as usize;
        if len > MAX_PSO_STRING_BYTES {
            return Err(HRESULT_INVALIDARG);
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| HRESULT_INVALIDARG)
    }

    fn opt_words(&mut self) -> Result<Option<Vec<u32>>, i32> {
        match self.u8()? {
            0 => Ok(None),
            1 => {
                let count = self.u32()? as usize;
                if count > MAX_SPIRV_WORDS {
                    return Err(HRESULT_INVALIDARG);
                }
                let byte_len = count.checked_mul(4).ok_or(HRESULT_INVALIDARG)?;
                let raw = self.take(byte_len)?;
                let mut words = Vec::with_capacity(count);
                for chunk in raw.chunks_exact(4) {
                    words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(Some(words))
            }
            _ => Err(HRESULT_INVALIDARG),
        }
    }
}

fn verify_envelope<'a>(
    blob: &'a [u8],
    magic: [u8; 4],
    expected: &PipelineCacheIdentity,
) -> Result<Cursor<'a>, i32> {
    if blob.len() < 20 + TRAILER_SHA256_BYTES || blob.len() > MAX_PSO_BLOB_BYTES {
        return Err(HRESULT_INVALIDARG);
    }
    let body_len = blob.len() - TRAILER_SHA256_BYTES;
    let body = &blob[..body_len];
    let want_sha = &blob[body_len..];
    if sha256(body) != want_sha {
        return Err(HRESULT_INVALIDARG);
    }
    let mut cur = Cursor::new(body);
    let hdr_magic = cur.take(4)?;
    if hdr_magic != magic {
        return Err(HRESULT_INVALIDARG);
    }
    let ver = cur.u32()?;
    if ver != PIPELINE_BLOB_VERSION {
        return Err(HRESULT_INVALIDARG);
    }
    let vendor_id = cur.u32()?;
    let device_id = cur.u32()?;
    let driver_version = cur.u32()?;
    let compiler_tag = cur.string()?;
    if vendor_id != expected.vendor_id || device_id != expected.device_id {
        return Err(D3D12_ERROR_ADAPTER_NOT_FOUND);
    }
    if driver_version != expected.driver_version || compiler_tag != expected.compiler_tag {
        return Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    }
    Ok(cur)
}

fn encode_payload_body(out: &mut Vec<u8>, p: &CachedPsoPayload) {
    out.push(u8::from(p.is_compute));
    out.extend_from_slice(&p.desc_hash.to_le_bytes());
    push_opt_words(out, p.vs_spirv.as_deref());
    push_opt_words(out, p.gs_spirv.as_deref());
    push_opt_words(out, p.as_spirv.as_deref());
    push_opt_words(out, p.ms_spirv.as_deref());
    push_opt_words(out, p.ps_spirv.as_deref());
    push_opt_words(out, p.cs_spirv.as_deref());

    out.extend_from_slice(&(p.bindings.len() as u32).to_le_bytes());
    for b in &p.bindings {
        out.extend_from_slice(&b.kind.to_le_bytes());
        out.extend_from_slice(&b.register.to_le_bytes());
        out.extend_from_slice(&b.space.to_le_bytes());
        out.extend_from_slice(&b.spirv_binding.to_le_bytes());
    }

    out.extend_from_slice(&(p.vs_inputs.len() as u32).to_le_bytes());
    for (name, idx, loc) in &p.vs_inputs {
        push_str(out, name);
        out.extend_from_slice(&idx.to_le_bytes());
        out.extend_from_slice(&loc.to_le_bytes());
    }

    out.extend_from_slice(&(p.input_elements.len() as u32).to_le_bytes());
    for ie in &p.input_elements {
        push_str(out, &ie.semantic_name);
        out.extend_from_slice(&ie.semantic_index.to_le_bytes());
        out.extend_from_slice(&ie.dxgi_format.to_le_bytes());
        out.extend_from_slice(&ie.input_slot.to_le_bytes());
        out.extend_from_slice(&ie.aligned_byte_offset.to_le_bytes());
        out.extend_from_slice(&ie.input_slot_class.to_le_bytes());
        out.extend_from_slice(&ie.instance_data_step_rate.to_le_bytes());
    }

    out.extend_from_slice(&p.fill_mode.to_le_bytes());
    out.extend_from_slice(&p.cull_mode.to_le_bytes());
    out.push(u8::from(p.front_ccw));
    out.extend_from_slice(&p.depth_bias.to_le_bytes());
    out.extend_from_slice(&p.slope_scaled_depth_bias.to_bits().to_le_bytes());
    out.push(u8::from(p.depth_enable));
    out.push(u8::from(p.depth_write));
    out.extend_from_slice(&p.depth_func.to_le_bytes());
    out.push(u8::from(p.depth_bounds_test_enable));
    for i in 0..8 {
        out.push(u8::from(p.blend_enable[i]));
        out.extend_from_slice(&p.src_blend[i].to_le_bytes());
        out.extend_from_slice(&p.dst_blend[i].to_le_bytes());
        out.extend_from_slice(&p.blend_op[i].to_le_bytes());
        out.extend_from_slice(&p.src_blend_alpha[i].to_le_bytes());
        out.extend_from_slice(&p.dst_blend_alpha[i].to_le_bytes());
        out.extend_from_slice(&p.blend_op_alpha[i].to_le_bytes());
        out.push(p.write_mask[i]);
    }
    out.extend_from_slice(&p.num_rts.to_le_bytes());
    for fmt in p.rtv_formats {
        out.extend_from_slice(&fmt.to_le_bytes());
    }
    out.extend_from_slice(&p.dsv_format.to_le_bytes());
}

fn decode_payload_body(cur: &mut Cursor<'_>) -> Result<CachedPsoPayload, i32> {
    let is_compute = cur.bool()?;
    let desc_hash = cur.u64()?;
    let vs_spirv = cur.opt_words()?;
    let gs_spirv = cur.opt_words()?;
    let as_spirv = cur.opt_words()?;
    let ms_spirv = cur.opt_words()?;
    let ps_spirv = cur.opt_words()?;
    let cs_spirv = cur.opt_words()?;

    let binding_count = cur.u32()? as usize;
    if binding_count > MAX_PSO_BINDINGS
        || binding_count > cur.bytes.len().saturating_sub(cur.pos) / 16
    {
        return Err(HRESULT_INVALIDARG);
    }
    let mut bindings = Vec::with_capacity(binding_count);
    for _ in 0..binding_count {
        bindings.push(D3d12ExecShaderBindingSpec {
            kind: cur.u32()?,
            register: cur.u32()?,
            space: cur.u32()?,
            spirv_binding: cur.u32()?,
        });
    }

    let vs_in_count = cur.u32()? as usize;
    if vs_in_count > MAX_PSO_VS_INPUTS || vs_in_count > cur.bytes.len().saturating_sub(cur.pos) / 12
    {
        return Err(HRESULT_INVALIDARG);
    }
    let mut vs_inputs = Vec::with_capacity(vs_in_count);
    for _ in 0..vs_in_count {
        vs_inputs.push((cur.string()?, cur.u32()?, cur.u32()?));
    }

    let elem_count = cur.u32()? as usize;
    if elem_count > MAX_PSO_INPUT_ELEMENTS
        || elem_count > cur.bytes.len().saturating_sub(cur.pos) / 28
    {
        return Err(HRESULT_INVALIDARG);
    }
    let mut input_elements = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        input_elements.push(D3d12ExecInputElement {
            semantic_name: cur.string()?,
            semantic_index: cur.u32()?,
            dxgi_format: cur.u32()?,
            input_slot: cur.u32()?,
            aligned_byte_offset: cur.u32()?,
            input_slot_class: cur.u32()?,
            instance_data_step_rate: cur.u32()?,
        });
    }

    let fill_mode = cur.u32()?;
    let cull_mode = cur.u32()?;
    let front_ccw = cur.bool()?;
    let depth_bias = cur.i32()?;
    let slope_scaled_depth_bias = cur.f32()?;
    if !slope_scaled_depth_bias.is_finite() {
        return Err(HRESULT_INVALIDARG);
    }
    let depth_enable = cur.bool()?;
    let depth_write = cur.bool()?;
    let depth_func = cur.u32()?;
    let depth_bounds_test_enable = cur.bool()?;

    let mut blend_enable = [false; 8];
    let mut src_blend = [0u32; 8];
    let mut dst_blend = [0u32; 8];
    let mut blend_op = [0u32; 8];
    let mut src_blend_alpha = [0u32; 8];
    let mut dst_blend_alpha = [0u32; 8];
    let mut blend_op_alpha = [0u32; 8];
    let mut write_mask = [0u8; 8];
    for i in 0..8 {
        blend_enable[i] = cur.bool()?;
        src_blend[i] = cur.u32()?;
        dst_blend[i] = cur.u32()?;
        blend_op[i] = cur.u32()?;
        src_blend_alpha[i] = cur.u32()?;
        dst_blend_alpha[i] = cur.u32()?;
        blend_op_alpha[i] = cur.u32()?;
        write_mask[i] = cur.u8()?;
    }

    let num_rts = cur.u32()?;
    if num_rts > 8 {
        return Err(HRESULT_INVALIDARG);
    }
    let mut rtv_formats = [0u32; 8];
    for dst in &mut rtv_formats {
        *dst = cur.u32()?;
    }
    let dsv_format = cur.u32()?;

    Ok(CachedPsoPayload {
        is_compute,
        desc_hash,
        vs_spirv,
        gs_spirv,
        as_spirv,
        ms_spirv,
        ps_spirv,
        cs_spirv,
        bindings,
        vs_inputs,
        input_elements,
        fill_mode,
        cull_mode,
        front_ccw,
        depth_bias,
        slope_scaled_depth_bias,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable,
        blend_enable,
        src_blend,
        dst_blend,
        blend_op,
        src_blend_alpha,
        dst_blend_alpha,
        blend_op_alpha,
        write_mask,
        num_rts,
        rtv_formats,
        dsv_format,
    })
}

/// Serializes one compiled PSO into an `ALPB` blob for `ID3D12PipelineState::GetCachedBlob`.
#[must_use]
pub fn encode_pipeline_blob(
    identity: &PipelineCacheIdentity,
    payload: &CachedPsoPayload,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    push_identity_header(&mut out, ALPB_MAGIC, identity);
    encode_payload_body(&mut out, payload);
    finalize_with_sha256(out)
}

/// Validates and decodes an `ALPB` blob (`D3D12_CACHED_PIPELINE_STATE`), rejecting corrupt,
/// truncated, wrong-adapter (`D3D12_ERROR_ADAPTER_NOT_FOUND`), or stale-driver
/// (`D3D12_ERROR_DRIVER_VERSION_MISMATCH`) blobs cleanly.
pub fn decode_pipeline_blob(
    blob: &[u8],
    expected: &PipelineCacheIdentity,
) -> Result<CachedPsoPayload, i32> {
    let mut cur = verify_envelope(blob, ALPB_MAGIC, expected)?;
    let payload = decode_payload_body(&mut cur)?;
    if cur.pos != cur.bytes.len() {
        return Err(HRESULT_INVALIDARG);
    }
    Ok(payload)
}

/// Serializes an `ID3D12PipelineLibrary` entry map into a SHA-256-verified `ALPL` archive.
#[must_use]
pub fn encode_pipeline_library(
    identity: &PipelineCacheIdentity,
    entries: &BTreeMap<String, CachedPsoPayload>,
) -> Vec<u8> {
    let prealloc = 128usize
        .saturating_add(entries.len().saturating_mul(512))
        .min(MAX_PSO_BLOB_BYTES);
    let mut out = Vec::with_capacity(prealloc);
    push_identity_header(&mut out, ALPL_MAGIC, identity);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, payload) in entries {
        push_str(&mut out, name);
        let mut entry_bytes = Vec::with_capacity(256);
        encode_payload_body(&mut entry_bytes, payload);
        out.extend_from_slice(&(entry_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&entry_bytes);
    }
    finalize_with_sha256(out)
}

/// Validates and decodes an `ALPL` blob (`ID3D12Device1::CreatePipelineLibrary`).
/// Passing an empty slice (`&[]`) produces an empty map matching D3D12 fresh-library behavior.
pub fn decode_pipeline_library(
    blob: &[u8],
    expected: &PipelineCacheIdentity,
) -> Result<BTreeMap<String, CachedPsoPayload>, i32> {
    if blob.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut cur = verify_envelope(blob, ALPL_MAGIC, expected)?;
    let count = cur.u32()? as usize;
    if count > MAX_PIPELINE_LIBRARY_ENTRIES || count > cur.bytes.len().saturating_sub(cur.pos) / 8 {
        return Err(HRESULT_INVALIDARG);
    }
    let mut map = BTreeMap::new();
    for _ in 0..count {
        let name = cur.string()?;
        let entry_len = cur.u32()? as usize;
        let entry_slice = cur.take(entry_len)?;
        let mut sub = Cursor::new(entry_slice);
        let payload = decode_payload_body(&mut sub)?;
        if sub.pos != sub.bytes.len() {
            return Err(HRESULT_INVALIDARG);
        }
        if map.contains_key(&name) {
            return Err(HRESULT_INVALIDARG);
        }
        map.insert(name, payload);
    }
    if cur.pos != cur.bytes.len() {
        return Err(HRESULT_INVALIDARG);
    }
    Ok(map)
}

/// Computes a deterministic hash of fixed pipeline description parameters and shader bytecodes.
#[must_use]
pub fn compute_pso_desc_hash(parts: &[&[u8]], fixed_words: &[u32]) -> u64 {
    let parts_bytes = parts.iter().fold(0usize, |acc, p| {
        acc.saturating_add(4).saturating_add(p.len())
    });
    let cap = parts_bytes
        .saturating_add(fixed_words.len().saturating_mul(4))
        .min(MAX_PSO_BLOB_BYTES);
    let mut buf = Vec::with_capacity(cap);
    for p in parts {
        buf.extend_from_slice(&(p.len() as u32).to_le_bytes());
        buf.extend_from_slice(p);
    }
    for &w in fixed_words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    let h = sha256(&buf);
    u64::from_le_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_identity() -> PipelineCacheIdentity {
        PipelineCacheIdentity {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 5_608_100,
            compiler_tag: "al-shader-test".to_owned(),
        }
    }

    fn sample_payload() -> CachedPsoPayload {
        CachedPsoPayload {
            is_compute: false,
            desc_hash: 0x1234_5678_9ABC_DEF0,
            vs_spirv: Some(vec![0x0723_0203, 0x0001_0500, 0, 1, 0]),
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(vec![0x0723_0203, 0x0001_0500, 0, 2, 0]),
            cs_spirv: None,
            bindings: vec![D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: 0,
            }],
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
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: false,
            depth_func: 4,
            depth_bounds_test_enable: true,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 40,
        }
    }

    #[test]
    fn pso_blob_round_trip_and_tamper_detection() {
        let id = test_identity();
        let payload = sample_payload();
        let encoded = encode_pipeline_blob(&id, &payload);
        let decoded = decode_pipeline_blob(&encoded, &id).expect("valid ALPB decode");
        assert_eq!(decoded, payload);
        assert!(decoded.depth_bounds_test_enable);

        // Corruption / bit flip -> E_INVALIDARG
        let mut corrupt = encoded.clone();
        corrupt[24] ^= 0xFF;
        assert_eq!(decode_pipeline_blob(&corrupt, &id), Err(HRESULT_INVALIDARG));

        // Truncated -> E_INVALIDARG
        assert_eq!(
            decode_pipeline_blob(&encoded[..encoded.len() / 2], &id),
            Err(HRESULT_INVALIDARG)
        );

        // Different GPU -> D3D12_ERROR_ADAPTER_NOT_FOUND
        let other_gpu = PipelineCacheIdentity {
            device_id: 0x2684,
            ..id.clone()
        };
        assert_eq!(
            decode_pipeline_blob(&encoded, &other_gpu),
            Err(D3D12_ERROR_ADAPTER_NOT_FOUND)
        );

        // Different driver version -> D3D12_ERROR_DRIVER_VERSION_MISMATCH
        let newer_drv = PipelineCacheIdentity {
            driver_version: id.driver_version + 1,
            ..id
        };
        assert_eq!(
            decode_pipeline_blob(&encoded, &newer_drv),
            Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH)
        );
    }

    #[test]
    fn pipeline_library_empty_and_multi_entry_round_trip() {
        let id = test_identity();
        let empty = decode_pipeline_library(&[], &id).expect("empty blob creates empty library");
        assert!(empty.is_empty());

        let empty_ser = encode_pipeline_library(&id, &empty);
        assert_eq!(decode_pipeline_library(&empty_ser, &id).unwrap().len(), 0);

        let mut map = BTreeMap::new();
        map.insert("MainRender".to_owned(), sample_payload());
        let mut compute = sample_payload();
        compute.is_compute = true;
        compute.cs_spirv = Some(vec![0x0723_0203, 0x0001_0500, 0, 99]);
        map.insert("PostBlur".to_owned(), compute);

        let bytes = encode_pipeline_library(&id, &map);
        let decoded = decode_pipeline_library(&bytes, &id).expect("valid ALPL round-trip");
        assert_eq!(decoded, map);
        assert_eq!(
            decode_pipeline_library(b"NOT_ALPL", &id),
            Err(HRESULT_INVALIDARG)
        );
    }

    #[test]
    fn pipeline_library_rejects_corrupt_header_checksum_duplicates_and_bad_num_rts() {
        let id = test_identity();
        let payload = sample_payload();
        let mut map = BTreeMap::new();
        map.insert("PassA".to_owned(), payload.clone());

        // 1. Corrupt magic with recomputed valid SHA-256 -> E_INVALIDARG
        let mut bad_magic = Vec::new();
        push_identity_header(&mut bad_magic, *b"XXXX", &id);
        bad_magic.extend_from_slice(&0u32.to_le_bytes());
        let bad_magic = finalize_with_sha256(bad_magic);
        assert_eq!(
            decode_pipeline_library(&bad_magic, &id),
            Err(HRESULT_INVALIDARG)
        );

        // 2. Corrupt version with recomputed valid SHA-256 -> E_INVALIDARG
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&ALPL_MAGIC);
        bad_ver.extend_from_slice(&(PIPELINE_BLOB_VERSION + 1).to_le_bytes());
        bad_ver.extend_from_slice(&id.vendor_id.to_le_bytes());
        bad_ver.extend_from_slice(&id.device_id.to_le_bytes());
        bad_ver.extend_from_slice(&id.driver_version.to_le_bytes());
        push_str(&mut bad_ver, &id.compiler_tag);
        bad_ver.extend_from_slice(&0u32.to_le_bytes());
        let bad_ver = finalize_with_sha256(bad_ver);
        assert_eq!(
            decode_pipeline_library(&bad_ver, &id),
            Err(HRESULT_INVALIDARG)
        );

        // 3. Corrupt SHA-256 trailer -> E_INVALIDARG
        let mut bad_sha = encode_pipeline_library(&id, &map);
        let last = bad_sha.len() - 1;
        bad_sha[last] ^= 0x5A;
        assert_eq!(
            decode_pipeline_library(&bad_sha, &id),
            Err(HRESULT_INVALIDARG)
        );

        // 4. Duplicate pipeline name inside ALPL archive with valid SHA-256 -> E_INVALIDARG
        let mut dup = Vec::new();
        push_identity_header(&mut dup, ALPL_MAGIC, &id);
        dup.extend_from_slice(&2u32.to_le_bytes());
        for _ in 0..2 {
            push_str(&mut dup, "DupName");
            let mut entry_bytes = Vec::new();
            encode_payload_body(&mut entry_bytes, &payload);
            dup.extend_from_slice(&(entry_bytes.len() as u32).to_le_bytes());
            dup.extend_from_slice(&entry_bytes);
        }
        let dup = finalize_with_sha256(dup);
        assert_eq!(decode_pipeline_library(&dup, &id), Err(HRESULT_INVALIDARG));

        // 5. Invalid num_rts (> 8) in ALPB blob with valid SHA-256 -> E_INVALIDARG
        let mut bad_rts = payload;
        bad_rts.num_rts = 9;
        let bad_rts_blob = encode_pipeline_blob(&id, &bad_rts);
        assert_eq!(
            decode_pipeline_blob(&bad_rts_blob, &id),
            Err(HRESULT_INVALIDARG)
        );

        // 6. Entry count overflow (u32::MAX) with valid SHA-256 -> E_INVALIDARG
        let mut huge_count = Vec::new();
        push_identity_header(&mut huge_count, ALPL_MAGIC, &id);
        huge_count.extend_from_slice(&u32::MAX.to_le_bytes());
        let huge_count = finalize_with_sha256(huge_count);
        assert_eq!(
            decode_pipeline_library(&huge_count, &id),
            Err(HRESULT_INVALIDARG)
        );

        // 7. Trailing garbage bytes after ALPL body with valid SHA-256 -> E_INVALIDARG
        let mut trailing = encode_pipeline_library(&id, &map);
        trailing.truncate(trailing.len() - TRAILER_SHA256_BYTES);
        trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let trailing = finalize_with_sha256(trailing);
        assert_eq!(
            decode_pipeline_library(&trailing, &id),
            Err(HRESULT_INVALIDARG)
        );
    }

    #[test]
    fn pso_library_malformed_blob_fuzz_1000_no_panics() {
        let id = test_identity();
        let mut map = BTreeMap::new();
        map.insert("MainRender".to_owned(), sample_payload());
        let seed_blob = encode_pipeline_blob(&id, &sample_payload());
        let seed_lib = encode_pipeline_library(&id, &map);

        let mut state: u64 = 0xA197_0699_1337_C0DE;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for i in 0..1000usize {
            let candidate = match i % 5 {
                0 => {
                    // Mutated ALPL blob.
                    let mut m = seed_lib.clone();
                    let flips = 1 + ((next_u64() % 6) as usize);
                    for _ in 0..flips {
                        let pos = (next_u64() as usize) % m.len();
                        m[pos] ^= (next_u64() & 0xFF) as u8;
                    }
                    m
                }
                1 => {
                    // Mutated ALPB blob.
                    let mut m = seed_blob.clone();
                    let flips = 1 + ((next_u64() % 6) as usize);
                    for _ in 0..flips {
                        let pos = (next_u64() as usize) % m.len();
                        m[pos] ^= (next_u64() & 0xFF) as u8;
                    }
                    m
                }
                2 => {
                    // Truncated ALPL / ALPB slice.
                    let src = if (i & 1) == 0 { &seed_lib } else { &seed_blob };
                    let cut = (next_u64() as usize) % src.len().max(1);
                    src[..cut].to_vec()
                }
                3 => {
                    // Valid SHA-256 envelope with corrupted random body.
                    let magic = if (i & 1) == 0 { ALPL_MAGIC } else { ALPB_MAGIC };
                    let mut body = Vec::with_capacity(96);
                    push_identity_header(&mut body, magic, &id);
                    let extra = (next_u64() % 64) as usize;
                    for _ in 0..extra {
                        body.push((next_u64() & 0xFF) as u8);
                    }
                    finalize_with_sha256(body)
                }
                _ => {
                    // Random bytes.
                    let len = (next_u64() % 128) as usize;
                    let mut r = vec![0u8; len];
                    for b in &mut r {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    r
                }
            };

            let _ = decode_pipeline_blob(&candidate, &id);
            let _ = decode_pipeline_library(&candidate, &id);
        }
    }
}
