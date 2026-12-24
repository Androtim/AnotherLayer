//! Pure-Rust Xiph.org Vorbis I audio decoder for Media Foundation
//! (`IMFSourceReader` and `IMFTransform`).
//!
//! Written strictly from the public Xiph.org Vorbis I specification using
//! Rust `std` only (zero external crates).

use crate::d3d12_com::{E_OUTOFMEMORY, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_END_OF_STREAM,
    MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
    MF_MEDIA_TYPE_AUDIO, MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED,
    MF_MT_FIXED_SIZE_SAMPLES, MF_MT_MAJOR_TYPE, MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
};
use crate::mfplat_ebml::MF_AUDIO_FORMAT_VORBIS;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

const MAX_VORBIS_CHANNELS: u16 = 8;
const MAX_VORBIS_COMMENTS: u32 = 65_536;
const MAX_VORBIS_HEADER_BYTES: usize = 4 * 1024 * 1024;
const MAX_CODEBOOK_ENTRIES: usize = 65_536;
const MAX_CODEBOOK_QUANT_VALUES: usize = 1_048_576;
const MAX_HUFF_NODES: usize = 200_000;
const MAX_FLOOR1_VALUES: usize = 65;

/// Requested output format for Vorbis streams in `IMFSourceReader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VorbisOutputFormat {
    #[default]
    Pcm16,
    Float32,
    NativeVorbis,
}

impl VorbisOutputFormat {
    /// Returns the Media Foundation subtype GUID for this output format.
    #[must_use]
    pub const fn subtype_guid(self) -> crate::d3d12_com::Guid {
        match self {
            Self::Pcm16 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
            Self::NativeVorbis => MF_AUDIO_FORMAT_VORBIS,
        }
    }

    /// Returns bits per sample for decoded PCM/Float formats (`0` for compressed passthrough).
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Float32 => 32,
            Self::NativeVorbis => 0,
        }
    }

    /// Validates a requested `SetCurrentMediaType` against the Vorbis stream parameters.
    pub fn validate_media_type(
        store: &MfAttributesStore,
        expected_channels: u16,
        expected_sample_rate: u32,
    ) -> Result<Self, i32> {
        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
            if major != MF_MEDIA_TYPE_AUDIO {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
            if ch != u32::from(expected_channels) {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
            if rate != expected_sample_rate {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        let subtype = store.get_guid(MF_MT_SUBTYPE).unwrap_or(MF_AUDIO_FORMAT_PCM);
        let bits = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE).ok();
        if subtype == MF_AUDIO_FORMAT_VORBIS {
            Ok(Self::NativeVorbis)
        } else if subtype == MF_AUDIO_FORMAT_PCM {
            match bits {
                None | Some(16) => Ok(Self::Pcm16),
                Some(_) => Err(MF_E_INVALIDMEDIATYPE),
            }
        } else if subtype == MF_AUDIO_FORMAT_FLOAT {
            match bits {
                None | Some(32) => Ok(Self::Float32),
                Some(_) => Err(MF_E_INVALIDMEDIATYPE),
            }
        } else {
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        }
    }
}

/// Returns the standard 256-entry Vorbis I `FLOOR1_fromdB_LOOKUP` linear amplitude table.
#[must_use]
pub fn floor1_from_db_lookup() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = [0.0f32; 256];
        for (i, slot) in out.iter_mut().enumerate() {
            let db_step = (i as f64 - 255.0) * (7.0 / 256.0);
            *slot = 10.0_f64.powf(db_step) as f32;
        }
        out[255] = 1.0;
        out
    })
}

/// Vorbis I `ilog(x)` helper (Section 9.2.1): number of bits required to represent `x` (`0` if `x <= 0`).
#[must_use]
pub const fn vorbis_ilog(x: i32) -> u8 {
    if x <= 0 {
        0
    } else {
        (32 - (x as u32).leading_zeros()) as u8
    }
}

/// Vorbis I `float32_unpack(x)` helper (Section 9.2.2).
#[must_use]
pub fn vorbis_float32_unpack(x: u32) -> f64 {
    let mut mantissa = (x & 0x001F_FFFF) as i32;
    let sign = x & 0x8000_0000;
    let exponent = ((x & 0x7FE0_0000) >> 21) as i32;
    if sign != 0 {
        mantissa = -mantissa;
    }
    f64::from(mantissa) * 2.0_f64.powi(exponent - 788)
}

/// Vorbis I `lookup1_values(entries, dimensions)` helper (Section 9.2.3).
#[must_use]
pub fn vorbis_lookup1_values(entries: usize, dimensions: usize) -> usize {
    if dimensions == 0 || entries == 0 {
        return 0;
    }
    if dimensions == 1 {
        return entries;
    }
    if entries == 1 {
        return 1;
    }
    let mut r = (entries as f64)
        .powf(1.0 / (dimensions as f64))
        .floor()
        .max(0.0) as usize;
    let fits = |base: usize| -> bool {
        if base <= 1 {
            return base <= entries;
        }
        let mut acc = 1usize;
        for _ in 0..dimensions {
            let Some(next) = acc.checked_mul(base) else {
                return false;
            };
            if next > entries {
                return false;
            }
            acc = next;
        }
        true
    };
    while r > 0 && !fits(r) {
        r -= 1;
    }
    while let Some(next_r) = r.checked_add(1) {
        if !fits(next_r) {
            break;
        }
        r = next_r;
    }
    r
}

/// Vorbis I `low_neighbor(v, x)` helper (Section 9.2.4).
#[must_use]
pub fn vorbis_low_neighbor(v: &[i32], x: usize) -> usize {
    let Some(&target) = v.get(x) else {
        return 0;
    };
    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    for (i, &val) in v.iter().enumerate().take(x) {
        if val < target && val > best_val {
            best_val = val;
            best_idx = i;
        }
    }
    best_idx
}

/// Vorbis I `high_neighbor(v, x)` helper (Section 9.2.5).
#[must_use]
pub fn vorbis_high_neighbor(v: &[i32], x: usize) -> usize {
    let Some(&target) = v.get(x) else {
        return 0;
    };
    let mut best_idx = 0usize;
    let mut best_val = i32::MAX;
    for (i, &val) in v.iter().enumerate().take(x) {
        if val > target && val < best_val {
            best_val = val;
            best_idx = i;
        }
    }
    best_idx
}

/// Vorbis I `render_point(x0, y0, x1, y1, x)` helper (Section 9.2.6).
#[must_use]
pub fn vorbis_render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let adx = i64::from(x1) - i64::from(x0);
    if adx == 0 {
        return y0;
    }
    let dy = i64::from(y1) - i64::from(y0);
    let ady = dy.abs();
    let err = ady.saturating_mul(i64::from(x) - i64::from(x0));
    let off = if err == i64::MIN && adx == -1 {
        i64::MAX
    } else {
        err / adx
    };
    let res = if dy < 0 {
        i64::from(y0).saturating_sub(off)
    } else {
        i64::from(y0).saturating_add(off)
    };
    res.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Vorbis I `render_line(x0, y0, x1, y1, v)` helper (Section 9.2.7), clamped safely to `v.len()`.
pub fn vorbis_render_line(x0: i32, y0: i32, x1: i32, y1: i32, v: &mut [i32]) {
    let x0_i64 = i64::from(x0);
    let x1_i64 = i64::from(x1);
    if x1_i64 <= x0_i64 || v.is_empty() {
        if x0_i64 >= 0 && (x0_i64 as usize) < v.len() {
            v[x0_i64 as usize] = y0;
        }
        return;
    }
    let dy = i64::from(y1) - i64::from(y0);
    let adx = x1_i64 - x0_i64;
    let ady_total = dy.abs();
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady = ady_total - base.abs() * adx;

    let mut err = 0i64;
    let mut y = i64::from(y0);
    if x0_i64 >= 0 && (x0_i64 as usize) < v.len() {
        v[x0_i64 as usize] = y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    }
    let limit = x1_i64.min(v.len() as i64);
    if limit <= 0 {
        return;
    }
    // Fast-forward past negative x coordinates in O(1) so extreme negative x0
    // (e.g. i32::MIN) cannot cause a multi-billion-iteration no-op loop.
    let start_x = if x0_i64 < -1 {
        let skip = i128::from(-1 - x0_i64);
        let err_total = skip * i128::from(ady);
        let adx_128 = i128::from(adx);
        let carries = err_total / adx_128;
        err = (err_total % adx_128) as i64;
        let y_delta = skip * i128::from(base) + carries * i128::from(sy - base);
        y = (i128::from(y) + y_delta).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        0i64
    } else {
        x0_i64 + 1
    };
    for x in start_x..limit {
        err += ady;
        if err >= adx {
            err -= adx;
            y = y.saturating_add(sy);
        } else {
            y = y.saturating_add(base);
        }
        if x >= 0 {
            v[x as usize] = y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        }
    }
}

// ---- LSB-first Vorbis Bitstream Reader ----

#[derive(Debug, Clone)]
struct VorbisBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> VorbisBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn remaining_bits(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(usize::from(self.bit_pos))
        }
    }

    fn read_bits_eop(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 || (n as usize) > self.remaining_bits() {
            return None;
        }
        let mut val = 0u32;
        let mut shift = 0u32;
        let mut rem = n;
        while rem > 0 {
            let byte = self.data[self.byte_pos];
            let avail = 8 - u32::from(self.bit_pos);
            let take = rem.min(avail);
            let mask = if take == 8 { 0xFF } else { (1u32 << take) - 1 };
            let bits = (u32::from(byte) >> self.bit_pos) & mask;
            val |= bits << shift;
            shift += take;
            rem -= take;
            self.bit_pos += take as u8;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
        Some(val)
    }

    fn read_bit_eop(&mut self) -> Option<u8> {
        if self.byte_pos >= self.data.len() {
            return None;
        }
        let bit = (self.data[self.byte_pos] >> self.bit_pos) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Some(bit)
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, i32> {
        self.read_bits_eop(n)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    fn read_u8(&mut self) -> Result<u8, i32> {
        self.read_bits(8).map(|v| v as u8)
    }

    fn read_u32_le(&mut self) -> Result<u32, i32> {
        self.read_bits(32)
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, i32> {
        if len
            .checked_mul(8)
            .map_or(true, |bits| bits > self.remaining_bits())
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if self.bit_pos == 0 {
            let end = self
                .byte_pos
                .checked_add(len)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let slice = self
                .data
                .get(self.byte_pos..end)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                .to_vec();
            self.byte_pos = end;
            return Ok(slice);
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_u8()?);
        }
        Ok(out)
    }
}

// ---- Codebook & Canonical Huffman Tree ----

#[derive(Debug, Clone, Copy)]
enum HuffNode {
    Empty,
    Branch { left: u32, right: u32, full: bool },
    Leaf(u32),
}

fn huff_is_full(nodes: &[HuffNode], idx: usize) -> bool {
    match nodes[idx] {
        HuffNode::Empty => false,
        HuffNode::Branch { full, .. } => full,
        HuffNode::Leaf(_) => true,
    }
}

fn insert_huff(nodes: &mut Vec<HuffNode>, idx: usize, depth: u8, symbol: u32) -> Result<bool, i32> {
    match nodes[idx] {
        HuffNode::Leaf(_) => Ok(false),
        HuffNode::Empty => {
            if depth == 0 {
                nodes[idx] = HuffNode::Leaf(symbol);
                Ok(true)
            } else {
                if nodes.len() + 2 > MAX_HUFF_NODES {
                    return Err(E_OUTOFMEMORY);
                }
                let left = nodes.len() as u32;
                let right = left + 1;
                nodes.push(HuffNode::Empty);
                nodes.push(HuffNode::Empty);
                let ok = insert_huff(nodes, left as usize, depth - 1, symbol)?;
                if !ok {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let left_full = huff_is_full(nodes, left as usize);
                let right_full = huff_is_full(nodes, right as usize);
                nodes[idx] = HuffNode::Branch {
                    left,
                    right,
                    full: left_full && right_full,
                };
                Ok(true)
            }
        }
        HuffNode::Branch { left, right, full } => {
            if full || depth == 0 {
                return Ok(false);
            }
            let inserted = if insert_huff(nodes, left as usize, depth - 1, symbol)? {
                true
            } else {
                insert_huff(nodes, right as usize, depth - 1, symbol)?
            };
            if inserted {
                let left_full = huff_is_full(nodes, left as usize);
                let right_full = huff_is_full(nodes, right as usize);
                nodes[idx] = HuffNode::Branch {
                    left,
                    right,
                    full: left_full && right_full,
                };
            }
            Ok(inserted)
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CodebookQuantConfig {
    lookup_type: u8,
    minimum_value: f64,
    delta_value: f64,
    sequence_p: bool,
    lookup_values: usize,
    multiplicands: Vec<u16>,
}

#[derive(Debug, Clone)]
struct VorbisCodebook {
    dimensions: usize,
    entries: usize,
    used_entries: usize,
    nodes: Vec<HuffNode>,
    quant: CodebookQuantConfig,
}

impl VorbisCodebook {
    fn from_lengths(
        dimensions: usize,
        lengths: &[u8],
        quant: CodebookQuantConfig,
    ) -> Result<Self, i32> {
        let mut nodes = vec![HuffNode::Empty];
        let mut used_entries = 0usize;
        let mut single_len = 0u8;
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if len > 32 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            used_entries += 1;
            single_len = len;
            let ok = insert_huff(&mut nodes, 0, len, sym as u32)?;
            if !ok {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        if used_entries == 1 && single_len != 1 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if used_entries >= 2 && !huff_is_full(&nodes, 0) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok(Self {
            dimensions,
            entries: lengths.len(),
            used_entries,
            nodes,
            quant,
        })
    }

    fn lookup_type(&self) -> u8 {
        self.quant.lookup_type
    }

    fn parse(br: &mut VorbisBitReader<'_>) -> Result<Self, i32> {
        let sync = br.read_bits(24)?;
        if sync != 0x564342 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let dimensions = br.read_bits(16)? as usize;
        let entries = br.read_bits(24)? as usize;
        if entries == 0 || entries > MAX_CODEBOOK_ENTRIES {
            return Err(E_OUTOFMEMORY);
        }
        let ordered = br.read_bits(1)? != 0;
        let mut lengths = vec![0u8; entries];
        if !ordered {
            let sparse = br.read_bits(1)? != 0;
            for slot in &mut lengths {
                if sparse {
                    let used = br.read_bits(1)? != 0;
                    if used {
                        *slot = (br.read_bits(5)? + 1) as u8;
                    }
                } else {
                    *slot = (br.read_bits(5)? + 1) as u8;
                }
            }
        } else {
            let mut cur_entry = 0usize;
            let mut cur_len = br.read_bits(5)? + 1;
            while cur_entry < entries {
                if cur_len > 32 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let bits = u32::from(vorbis_ilog((entries - cur_entry) as i32));
                let number = br.read_bits(bits)? as usize;
                if cur_entry.saturating_add(number) > entries {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                for slot in &mut lengths[cur_entry..cur_entry + number] {
                    *slot = cur_len as u8;
                }
                cur_entry += number;
                cur_len += 1;
            }
        }

        let lookup_type = br.read_bits(4)? as u8;
        if lookup_type > 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut minimum_value = 0.0;
        let mut delta_value = 0.0;
        let mut sequence_p = false;
        let mut lookup_values = 0usize;
        let mut multiplicands = Vec::new();
        if lookup_type == 1 || lookup_type == 2 {
            if dimensions == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            minimum_value = vorbis_float32_unpack(br.read_bits(32)?);
            delta_value = vorbis_float32_unpack(br.read_bits(32)?);
            let value_bits = br.read_bits(4)? + 1;
            sequence_p = br.read_bits(1)? != 0;
            lookup_values = if lookup_type == 1 {
                vorbis_lookup1_values(entries, dimensions)
            } else {
                entries.checked_mul(dimensions).ok_or(E_OUTOFMEMORY)?
            };
            if lookup_values > MAX_CODEBOOK_QUANT_VALUES {
                return Err(E_OUTOFMEMORY);
            }
            if lookup_values
                .checked_mul(value_bits as usize)
                .map_or(true, |bits| bits > br.remaining_bits())
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            multiplicands.reserve(lookup_values);
            for _ in 0..lookup_values {
                multiplicands.push(br.read_bits(value_bits)? as u16);
            }
        }

        Self::from_lengths(
            dimensions,
            &lengths,
            CodebookQuantConfig {
                lookup_type,
                minimum_value,
                delta_value,
                sequence_p,
                lookup_values,
                multiplicands,
            },
        )
    }

    fn decode_scalar(&self, br: &mut VorbisBitReader<'_>) -> Option<u32> {
        if self.used_entries == 0 {
            return None;
        }
        let mut idx = 0usize;
        loop {
            match *self.nodes.get(idx)? {
                HuffNode::Leaf(sym) => return Some(sym),
                HuffNode::Empty => return None,
                HuffNode::Branch { left, right, .. } => {
                    let bit = br.read_bit_eop()?;
                    idx = if bit == 0 {
                        left as usize
                    } else {
                        right as usize
                    };
                }
            }
        }
    }

    fn decode_vq_into(&self, br: &mut VorbisBitReader<'_>, out: &mut [f64]) -> Option<()> {
        let entry = self.decode_scalar(br)? as usize;
        self.unpack_entry(entry, out);
        Some(())
    }

    fn unpack_entry(&self, entry: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.dimensions);
        if entry >= self.entries || self.dimensions == 0 {
            out.fill(0.0);
            return;
        }
        match self.quant.lookup_type {
            1 => {
                if self.quant.lookup_values == 0 {
                    out.fill(0.0);
                    return;
                }
                let mut last = 0.0f64;
                let mut index_divisor = 1u64;
                let lv = self.quant.lookup_values as u64;
                for slot in out.iter_mut() {
                    let mult_idx = ((entry as u64 / index_divisor) % lv) as usize;
                    let mult =
                        f64::from(self.quant.multiplicands.get(mult_idx).copied().unwrap_or(0));
                    let val = mult * self.quant.delta_value + self.quant.minimum_value + last;
                    if self.quant.sequence_p {
                        last = val;
                    }
                    *slot = val;
                    index_divisor = index_divisor.saturating_mul(lv);
                }
            }
            2 => {
                let mut last = 0.0f64;
                for (offset, slot) in (entry.saturating_mul(self.dimensions)..).zip(out.iter_mut())
                {
                    let mult = f64::from(*self.quant.multiplicands.get(offset).unwrap_or(&0));
                    let val = mult * self.quant.delta_value + self.quant.minimum_value + last;
                    if self.quant.sequence_p {
                        last = val;
                    }
                    *slot = val;
                }
            }
            _ => out.fill(0.0),
        }
    }
}

// ---- Floor 1, Residue, Mapping, Mode ----

#[derive(Debug, Clone)]
struct Floor1Class {
    dimensions: u8,
    subclasses: u8,
    masterbook: u8,
    subclass_books: Vec<i16>,
}

#[derive(Debug, Clone)]
struct Floor1 {
    partition_class_list: Vec<u8>,
    classes: Vec<Floor1Class>,
    multiplier: u8,
    x_list: Vec<i32>,
    low_neighbors: Vec<usize>,
    high_neighbors: Vec<usize>,
    sorted_indices: Vec<usize>,
}

impl Floor1 {
    fn parse(br: &mut VorbisBitReader<'_>, codebook_count: usize) -> Result<Self, i32> {
        let partitions = br.read_bits(5)? as usize;
        let mut partition_class_list = Vec::with_capacity(partitions);
        let mut max_class: Option<u8> = None;
        for _ in 0..partitions {
            let cls = br.read_bits(4)? as u8;
            max_class = Some(max_class.map_or(cls, |m| m.max(cls)));
            partition_class_list.push(cls);
        }
        let class_count = max_class.map_or(0, |m| usize::from(m) + 1);
        let mut classes = Vec::with_capacity(class_count);
        for _ in 0..class_count {
            let dimensions = (br.read_bits(3)? + 1) as u8;
            let subclasses = br.read_bits(2)? as u8;
            let masterbook = if subclasses != 0 {
                let mb = br.read_bits(8)? as usize;
                if mb >= codebook_count {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                mb as u8
            } else {
                0
            };
            let sub_count = 1usize << subclasses;
            let mut subclass_books = Vec::with_capacity(sub_count);
            for _ in 0..sub_count {
                let book = (br.read_bits(8)? as i16) - 1;
                if book >= 0 && (book as usize) >= codebook_count {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                subclass_books.push(book);
            }
            classes.push(Floor1Class {
                dimensions,
                subclasses,
                masterbook,
                subclass_books,
            });
        }
        let multiplier = (br.read_bits(2)? + 1) as u8;
        let rangebits = br.read_bits(4)?;
        let mut x_list = Vec::with_capacity(MAX_FLOOR1_VALUES);
        x_list.push(0);
        x_list.push(1i32 << rangebits);
        for &cls_idx in &partition_class_list {
            let cdim = usize::from(classes[usize::from(cls_idx)].dimensions);
            if x_list.len() + cdim > MAX_FLOOR1_VALUES {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            for _ in 0..cdim {
                x_list.push(br.read_bits(rangebits)? as i32);
            }
        }
        let values = x_list.len();
        let mut sorted_indices: Vec<usize> = (0..values).collect();
        sorted_indices.sort_by_key(|&idx| x_list[idx]);
        for win in sorted_indices.windows(2) {
            if x_list[win[0]] == x_list[win[1]] {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        let mut low_neighbors = vec![0usize; values];
        let mut high_neighbors = vec![0usize; values];
        for i in 2..values {
            low_neighbors[i] = vorbis_low_neighbor(&x_list, i);
            high_neighbors[i] = vorbis_high_neighbor(&x_list, i);
        }
        Ok(Self {
            partition_class_list,
            classes,
            multiplier,
            x_list,
            low_neighbors,
            high_neighbors,
            sorted_indices,
        })
    }

    fn decode_curve(
        &self,
        br: &mut VorbisBitReader<'_>,
        codebooks: &[VorbisCodebook],
        n2: usize,
    ) -> Option<Vec<i32>> {
        let nonzero = br.read_bit_eop()? != 0;
        if !nonzero {
            return None;
        }
        let range: i32 = match self.multiplier {
            1 => 256,
            2 => 128,
            3 => 86,
            _ => 64,
        };
        let range_bits = u32::from(vorbis_ilog(range - 1));
        let values = self.x_list.len();
        let mut y = Vec::with_capacity(values);
        y.push(br.read_bits_eop(range_bits)? as i32);
        y.push(br.read_bits_eop(range_bits)? as i32);

        for &cls_idx in &self.partition_class_list {
            let cls = &self.classes[usize::from(cls_idx)];
            let cdim = usize::from(cls.dimensions);
            let cbits = cls.subclasses;
            let mut cval = if cbits > 0 {
                codebooks[usize::from(cls.masterbook)].decode_scalar(br)?
            } else {
                0
            };
            let mask = (1u32 << cbits) - 1;
            for _ in 0..cdim {
                let book_idx = cls.subclass_books[(cval & mask) as usize];
                cval >>= cbits;
                let val = if book_idx >= 0 {
                    codebooks[book_idx as usize].decode_scalar(br)? as i32
                } else {
                    0
                };
                y.push(val);
            }
        }

        let mut final_y = vec![0i32; values];
        let mut step2_flag = vec![false; values];
        final_y[0] = y[0];
        final_y[1] = y[1];
        step2_flag[0] = true;
        step2_flag[1] = true;

        for i in 2..values {
            let low_n = self.low_neighbors[i];
            let high_n = self.high_neighbors[i];
            let predicted = vorbis_render_point(
                self.x_list[low_n],
                final_y[low_n],
                self.x_list[high_n],
                final_y[high_n],
                self.x_list[i],
            );
            let val = y[i];
            let highroom = range - predicted;
            let lowroom = predicted;
            let room = highroom.min(lowroom) * 2;
            if val != 0 {
                step2_flag[low_n] = true;
                step2_flag[high_n] = true;
                step2_flag[i] = true;
                final_y[i] = if val >= room {
                    if highroom > lowroom {
                        val - lowroom + predicted
                    } else {
                        predicted - val + highroom - 1
                    }
                } else if (val & 1) != 0 {
                    predicted - ((val + 1) >> 1)
                } else {
                    predicted + (val >> 1)
                };
            } else {
                step2_flag[i] = false;
                final_y[i] = predicted;
            }
        }

        let mut curve = vec![0i32; n2];
        let mult = i32::from(self.multiplier);
        let mut hx = 0i32;
        let mut lx = 0i32;
        let mut ly = final_y[0].saturating_mul(mult);
        for &idx in &self.sorted_indices[1..] {
            if step2_flag[idx] {
                let hy = final_y[idx].saturating_mul(mult);
                hx = self.x_list[idx];
                vorbis_render_line(lx, ly, hx, hy, &mut curve);
                lx = hx;
                ly = hy;
            }
        }
        if hx >= 0 && (hx as usize) < n2 {
            vorbis_render_line(hx, ly, n2 as i32, ly, &mut curve);
        }
        Some(curve)
    }
}

#[derive(Debug, Clone)]
struct VorbisResidue {
    residue_type: u16,
    begin: usize,
    end: usize,
    partition_size: usize,
    classifications: usize,
    classbook: usize,
    books: Vec<[Option<usize>; 8]>,
}

impl VorbisResidue {
    fn parse(br: &mut VorbisBitReader<'_>, codebooks: &[VorbisCodebook]) -> Result<Self, i32> {
        let residue_type = br.read_bits(16)? as u16;
        if residue_type > 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let begin = br.read_bits(24)? as usize;
        let end = br.read_bits(24)? as usize;
        let partition_size = (br.read_bits(24)? as usize) + 1;
        let classifications = (br.read_bits(6)? as usize) + 1;
        let classbook = br.read_bits(8)? as usize;
        if classbook >= codebooks.len() || codebooks[classbook].dimensions == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut cascade = Vec::with_capacity(classifications);
        for _ in 0..classifications {
            let low_bits = br.read_bits(3)? as u8;
            let bitflag = br.read_bits(1)? != 0;
            let high_bits = if bitflag { br.read_bits(5)? as u8 } else { 0 };
            cascade.push((high_bits << 3) | low_bits);
        }
        let mut books = Vec::with_capacity(classifications);
        for &c in &cascade {
            let mut row = [None; 8];
            for (j, slot) in row.iter_mut().enumerate() {
                if (c & (1u8 << j)) != 0 {
                    let book = br.read_bits(8)? as usize;
                    if book >= codebooks.len()
                        || codebooks[book].dimensions == 0
                        || codebooks[book].lookup_type() == 0
                    {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    *slot = Some(book);
                }
            }
            books.push(row);
        }
        Ok(Self {
            residue_type,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books,
        })
    }

    fn decode_into(
        &self,
        br: &mut VorbisBitReader<'_>,
        codebooks: &[VorbisCodebook],
        ch_list: &[usize],
        do_not_decode: &[bool],
        n2: usize,
        residue_vecs: &mut [Vec<f64>],
    ) {
        let total_ch = ch_list.len();
        if total_ch == 0 || do_not_decode.iter().all(|&d| d) {
            return;
        }
        let actual_size = if self.residue_type == 2 {
            n2.saturating_mul(total_ch)
        } else {
            n2
        };
        let limit_begin = self.begin.min(actual_size);
        let limit_end = self.end.min(actual_size);
        if limit_end <= limit_begin {
            return;
        }
        let n_to_read = limit_end - limit_begin;
        let partitions_to_read = n_to_read / self.partition_size;
        if partitions_to_read == 0 {
            return;
        }
        let classbook = &codebooks[self.classbook];
        let classwords = classbook.dimensions;
        if classwords == 0 {
            return;
        }

        const MAX_RESIDUE_VQ_OPS: usize = 2_097_152;
        let mut vq_ops = 0usize;
        let mut vq_scratch = Vec::new();
        if self.residue_type == 2 {
            let mut classifications = vec![0usize; partitions_to_read];
            'type2: for pass in 0..8usize {
                let mut part = 0usize;
                while part < partitions_to_read {
                    if pass == 0 {
                        let Some(temp) = classbook.decode_scalar(br) else {
                            break 'type2;
                        };
                        let mut t = temp as usize;
                        for i in (0..classwords).rev() {
                            if t == 0 {
                                break;
                            }
                            let cls = t % self.classifications;
                            t /= self.classifications;
                            if part + i < partitions_to_read {
                                classifications[part + i] = cls;
                            }
                        }
                    }
                    for _ in 0..classwords {
                        if part >= partitions_to_read {
                            break;
                        }
                        let vqclass = classifications[part];
                        if let Some(book_idx) = self.books[vqclass][pass] {
                            let book = &codebooks[book_idx];
                            let dim = book.dimensions;
                            if vq_scratch.len() < dim {
                                vq_scratch.resize(dim, 0.0);
                            }
                            let offset = limit_begin + part * self.partition_size;
                            let mut ii = 0usize;
                            while ii < self.partition_size {
                                vq_ops = vq_ops.saturating_add(dim.max(1));
                                if vq_ops > MAX_RESIDUE_VQ_OPS {
                                    break 'type2;
                                }
                                if book.decode_vq_into(br, &mut vq_scratch[..dim]).is_none() {
                                    break 'type2;
                                }
                                for (jj, &val) in vq_scratch[..dim].iter().enumerate() {
                                    let idx = offset + ii + jj;
                                    if idx < limit_end {
                                        let ch = ch_list[idx % total_ch];
                                        let bin = idx / total_ch;
                                        residue_vecs[ch][bin] += val;
                                    }
                                }
                                ii += dim;
                            }
                        }
                        part += 1;
                    }
                }
            }
            return;
        }

        let mut classifications = vec![vec![0usize; partitions_to_read]; total_ch];
        'type01: for pass in 0..8usize {
            let mut part = 0usize;
            while part < partitions_to_read {
                if pass == 0 {
                    for (j, &skip) in do_not_decode.iter().enumerate() {
                        if skip {
                            continue;
                        }
                        let Some(temp) = classbook.decode_scalar(br) else {
                            break 'type01;
                        };
                        let mut t = temp as usize;
                        for i in (0..classwords).rev() {
                            if t == 0 {
                                break;
                            }
                            let cls = t % self.classifications;
                            t /= self.classifications;
                            if part + i < partitions_to_read {
                                classifications[j][part + i] = cls;
                            }
                        }
                    }
                }
                for _ in 0..classwords {
                    if part >= partitions_to_read {
                        break;
                    }
                    for (j, &skip) in do_not_decode.iter().enumerate() {
                        if skip {
                            continue;
                        }
                        let vqclass = classifications[j][part];
                        if let Some(book_idx) = self.books[vqclass][pass] {
                            let book = &codebooks[book_idx];
                            let dim = book.dimensions;
                            if vq_scratch.len() < dim {
                                vq_scratch.resize(dim, 0.0);
                            }
                            let offset = limit_begin + part * self.partition_size;
                            let ch = ch_list[j];
                            if self.residue_type == 0 {
                                let step = (self.partition_size / dim).max(1);
                                for ii in 0..step {
                                    vq_ops = vq_ops.saturating_add(dim.max(1));
                                    if vq_ops > MAX_RESIDUE_VQ_OPS {
                                        break 'type01;
                                    }
                                    if book.decode_vq_into(br, &mut vq_scratch[..dim]).is_none() {
                                        break 'type01;
                                    }
                                    for (jj, &val) in vq_scratch[..dim].iter().enumerate() {
                                        let bin = offset + ii + jj * step;
                                        if bin < limit_end {
                                            residue_vecs[ch][bin] += val;
                                        }
                                    }
                                }
                            } else {
                                let mut ii = 0usize;
                                while ii < self.partition_size {
                                    vq_ops = vq_ops.saturating_add(dim.max(1));
                                    if vq_ops > MAX_RESIDUE_VQ_OPS {
                                        break 'type01;
                                    }
                                    if book.decode_vq_into(br, &mut vq_scratch[..dim]).is_none() {
                                        break 'type01;
                                    }
                                    for (jj, &val) in vq_scratch[..dim].iter().enumerate() {
                                        let bin = offset + ii + jj;
                                        if bin < limit_end {
                                            residue_vecs[ch][bin] += val;
                                        }
                                    }
                                    ii += dim;
                                }
                            }
                        }
                    }
                    part += 1;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Submap {
    floor: usize,
    residue: usize,
}

#[derive(Debug, Clone, Copy)]
struct CouplingStep {
    magnitude: usize,
    angle: usize,
}

#[derive(Debug, Clone)]
struct VorbisMapping {
    submaps: Vec<Submap>,
    coupling: Vec<CouplingStep>,
    mux: Vec<usize>,
}

impl VorbisMapping {
    fn parse(
        br: &mut VorbisBitReader<'_>,
        channels: usize,
        floor_count: usize,
        residue_count: usize,
    ) -> Result<Self, i32> {
        let mapping_type = br.read_bits(16)?;
        if mapping_type != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let submap_flag = br.read_bits(1)? != 0;
        let submap_count = if submap_flag {
            (br.read_bits(4)? as usize) + 1
        } else {
            1
        };
        let polar_flag = br.read_bits(1)? != 0;
        let coupling_steps = if polar_flag {
            (br.read_bits(8)? as usize) + 1
        } else {
            0
        };
        let ch_bits = u32::from(vorbis_ilog((channels as i32) - 1));
        let mut coupling = Vec::with_capacity(coupling_steps);
        for _ in 0..coupling_steps {
            let magnitude = br.read_bits(ch_bits)? as usize;
            let angle = br.read_bits(ch_bits)? as usize;
            if magnitude >= channels || angle >= channels || magnitude == angle {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            coupling.push(CouplingStep { magnitude, angle });
        }
        let reserved = br.read_bits(2)?;
        if reserved != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut mux = vec![0usize; channels];
        if submap_count > 1 {
            for slot in &mut mux {
                let m = br.read_bits(4)? as usize;
                if m >= submap_count {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                *slot = m;
            }
        }
        let mut submaps = Vec::with_capacity(submap_count);
        for _ in 0..submap_count {
            let _time = br.read_bits(8)?;
            let floor = br.read_bits(8)? as usize;
            let residue = br.read_bits(8)? as usize;
            if floor >= floor_count || residue >= residue_count {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            submaps.push(Submap { floor, residue });
        }
        Ok(Self {
            submaps,
            coupling,
            mux,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct VorbisMode {
    blockflag: bool,
    mapping: usize,
}

// ---- Parsed Vorbis I Headers ----

/// Parsed Vorbis I identification header (`\x01vorbis`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VorbisIdHeader {
    pub version: u32,
    pub channels: u16,
    pub sample_rate: u32,
    pub bitrate_maximum: i32,
    pub bitrate_nominal: i32,
    pub bitrate_minimum: i32,
    pub blocksize_0: usize,
    pub blocksize_1: usize,
    pub raw_packet: Vec<u8>,
}

/// Parses a Vorbis I identification header packet (`\x01vorbis`).
pub fn parse_vorbis_id_header(pkt: &[u8]) -> Result<VorbisIdHeader, i32> {
    if pkt.len() < 30 || pkt.len() > MAX_VORBIS_HEADER_BYTES || &pkt[0..7] != b"\x01vorbis" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = u32::from_le_bytes([pkt[7], pkt[8], pkt[9], pkt[10]]);
    let channels = u16::from(pkt[11]);
    let sample_rate = u32::from_le_bytes([pkt[12], pkt[13], pkt[14], pkt[15]]);
    let bitrate_maximum = i32::from_le_bytes([pkt[16], pkt[17], pkt[18], pkt[19]]);
    let bitrate_nominal = i32::from_le_bytes([pkt[20], pkt[21], pkt[22], pkt[23]]);
    let bitrate_minimum = i32::from_le_bytes([pkt[24], pkt[25], pkt[26], pkt[27]]);
    let bs0_exp = pkt[28] & 0x0F;
    let bs1_exp = pkt[28] >> 4;
    if version != 0
        || channels == 0
        || channels > MAX_VORBIS_CHANNELS
        || sample_rate == 0
        || !(6..=13).contains(&bs0_exp)
        || !(6..=13).contains(&bs1_exp)
        || bs0_exp > bs1_exp
        || (pkt[29] & 1) == 0
    {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(VorbisIdHeader {
        version,
        channels,
        sample_rate,
        bitrate_maximum,
        bitrate_nominal,
        bitrate_minimum,
        blocksize_0: 1usize << bs0_exp,
        blocksize_1: 1usize << bs1_exp,
        raw_packet: pkt.to_vec(),
    })
}

/// Parsed Vorbis I comment header (`\x03vorbis`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VorbisCommentHeader {
    pub vendor: String,
    pub comments: Vec<String>,
    pub raw_packet: Vec<u8>,
}

/// Parses a Vorbis I comment header packet (`\x03vorbis`).
pub fn parse_vorbis_comment_header(pkt: &[u8]) -> Result<VorbisCommentHeader, i32> {
    if pkt.len() < 16 || pkt.len() > MAX_VORBIS_HEADER_BYTES || &pkt[0..7] != b"\x03vorbis" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut br = VorbisBitReader::new(&pkt[7..]);
    let vendor_len = br.read_u32_le()? as usize;
    let vendor_bytes = br.read_bytes(vendor_len)?;
    let vendor = String::from_utf8_lossy(&vendor_bytes).into_owned();
    let comment_count = br.read_u32_le()?;
    if comment_count > MAX_VORBIS_COMMENTS {
        return Err(E_OUTOFMEMORY);
    }
    let mut comments = Vec::with_capacity((comment_count as usize).min(256));
    for _ in 0..comment_count {
        let len = br.read_u32_le()? as usize;
        let bytes = br.read_bytes(len)?;
        comments.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    let framing = br.read_bits(1)?;
    if framing == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(VorbisCommentHeader {
        vendor,
        comments,
        raw_packet: pkt.to_vec(),
    })
}

/// Complete parsed Vorbis I stream configuration (3 header packets).
#[derive(Debug, Clone)]
pub struct VorbisHeaders {
    pub id: VorbisIdHeader,
    pub comment: VorbisCommentHeader,
    codebooks: Vec<VorbisCodebook>,
    floors: Vec<Floor1>,
    residues: Vec<VorbisResidue>,
    mappings: Vec<VorbisMapping>,
    modes: Vec<VorbisMode>,
    pub raw_setup: Vec<u8>,
}

impl PartialEq for VorbisHeaders {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.comment == other.comment && self.raw_setup == other.raw_setup
    }
}

impl Eq for VorbisHeaders {}

impl VorbisHeaders {
    /// Parses all three Vorbis I headers (`\x01vorbis`, `\x03vorbis`, `\x05vorbis`).
    pub fn parse(id_pkt: &[u8], comment_pkt: &[u8], setup_pkt: &[u8]) -> Result<Self, i32> {
        let id = parse_vorbis_id_header(id_pkt)?;
        let comment = parse_vorbis_comment_header(comment_pkt)?;
        if setup_pkt.len() < 10
            || setup_pkt.len() > MAX_VORBIS_HEADER_BYTES
            || &setup_pkt[0..7] != b"\x05vorbis"
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut br = VorbisBitReader::new(&setup_pkt[7..]);

        const MAX_TOTAL_HUFF_NODES: usize = 512_000;
        let codebook_count = (br.read_bits(8)? as usize) + 1;
        let mut codebooks = Vec::with_capacity(codebook_count);
        let mut total_huff_nodes = 0usize;
        for _ in 0..codebook_count {
            let cb = VorbisCodebook::parse(&mut br)?;
            total_huff_nodes = total_huff_nodes.saturating_add(cb.nodes.len());
            if total_huff_nodes > MAX_TOTAL_HUFF_NODES {
                return Err(E_OUTOFMEMORY);
            }
            codebooks.push(cb);
        }

        let time_count = (br.read_bits(6)? as usize) + 1;
        for _ in 0..time_count {
            if br.read_bits(16)? != 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }

        let floor_count = (br.read_bits(6)? as usize) + 1;
        let mut floors = Vec::with_capacity(floor_count);
        for _ in 0..floor_count {
            let floor_type = br.read_bits(16)?;
            match floor_type {
                0 => return Err(MF_E_TOPO_CODEC_NOT_FOUND),
                1 => floors.push(Floor1::parse(&mut br, codebooks.len())?),
                _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
            }
        }

        let residue_count = (br.read_bits(6)? as usize) + 1;
        let mut residues = Vec::with_capacity(residue_count);
        for _ in 0..residue_count {
            residues.push(VorbisResidue::parse(&mut br, &codebooks)?);
        }

        let mapping_count = (br.read_bits(6)? as usize) + 1;
        let mut mappings = Vec::with_capacity(mapping_count);
        for _ in 0..mapping_count {
            mappings.push(VorbisMapping::parse(
                &mut br,
                usize::from(id.channels),
                floors.len(),
                residues.len(),
            )?);
        }

        let mode_count = (br.read_bits(6)? as usize) + 1;
        let mut modes = Vec::with_capacity(mode_count);
        for _ in 0..mode_count {
            let blockflag = br.read_bits(1)? != 0;
            let windowtype = br.read_bits(16)?;
            let transformtype = br.read_bits(16)?;
            let mapping = br.read_bits(8)? as usize;
            if windowtype != 0 || transformtype != 0 || mapping >= mappings.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            modes.push(VorbisMode { blockflag, mapping });
        }

        let framing = br.read_bits(1)?;
        if framing == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        Ok(Self {
            id,
            comment,
            codebooks,
            floors,
            residues,
            mappings,
            modes,
            raw_setup: setup_pkt.to_vec(),
        })
    }

    /// Reads only the packet header bits to determine the blocksize (`blocksize_0` or `blocksize_1`).
    #[must_use]
    pub fn packet_blocksize(&self, pkt: &[u8]) -> Option<usize> {
        let mut br = VorbisBitReader::new(pkt);
        let pkt_type = br.read_bit_eop()?;
        if pkt_type != 0 {
            return None;
        }
        let mode_bits = u32::from(vorbis_ilog((self.modes.len() as i32) - 1));
        let mode_idx = br.read_bits_eop(mode_bits)? as usize;
        let mode = self.modes.get(mode_idx)?;
        Some(if mode.blockflag {
            self.id.blocksize_1
        } else {
            self.id.blocksize_0
        })
    }

    /// Populates an `IMFMediaType` store for compressed native Vorbis or decoded PCM16/Float32.
    pub fn populate_media_type(
        &self,
        store: &MfAttributesStore,
        out_fmt: VorbisOutputFormat,
        xiph_user_data: &[u8],
    ) -> i32 {
        match out_fmt {
            VorbisOutputFormat::NativeVorbis => {
                for hr in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_VORBIS),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.id.channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.id.sample_rate),
                    store.set_u32(MF_MT_COMPRESSED, 1),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 0),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if hr != S_OK {
                        return hr;
                    }
                }
                if !xiph_user_data.is_empty() {
                    let hr = store.set_blob(MF_MT_USER_DATA, xiph_user_data);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            VorbisOutputFormat::Pcm16 | VorbisOutputFormat::Float32 => {
                let bits = out_fmt.bits_per_sample();
                let block_align = self.id.channels.saturating_mul(bits / 8);
                let avg_bytes = self.id.sample_rate.saturating_mul(u32::from(block_align));
                let channel_mask: u32 = match self.id.channels {
                    1 => 0x0000_0004,
                    2 => 0x0000_0003,
                    3 => 0x0000_0007,
                    4 => 0x0000_0033,
                    5 => 0x0000_0037,
                    6 => 0x0000_003F,
                    7 => 0x0000_013F,
                    8 => 0x0000_063F,
                    _ => 0,
                };
                for hr in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, out_fmt.subtype_guid()),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.id.channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.id.sample_rate),
                    store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bits)),
                    store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(block_align)),
                    store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes),
                    store.set_u32(MF_MT_COMPRESSED, 0),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
                    store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(block_align)),
                ] {
                    if hr != S_OK {
                        return hr;
                    }
                }
                if channel_mask != 0 {
                    let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, channel_mask);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
        }
    }
}

/// Packs the 3 Vorbis header packets using Xiph/Matroska lace framing for `MF_MT_USER_DATA`.
pub fn pack_vorbis_xiph_headers(
    id_pkt: &[u8],
    comment_pkt: &[u8],
    setup_pkt: &[u8],
) -> Result<Vec<u8>, i32> {
    let total = id_pkt
        .len()
        .saturating_add(comment_pkt.len())
        .saturating_add(setup_pkt.len());
    if total > MAX_VORBIS_HEADER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let mut out = Vec::with_capacity(total + 32);
    out.push(2);
    for pkt in [id_pkt, comment_pkt] {
        let mut rem = pkt.len();
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(id_pkt);
    out.extend_from_slice(comment_pkt);
    out.extend_from_slice(setup_pkt);
    Ok(out)
}

/// Tuple of `(id_packet, comment_packet, setup_packet)` unpacked from `MF_MT_USER_DATA`.
pub type VorbisHeaderPackets = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Unpacks 3 Vorbis header packets from Xiph/Matroska lace framing or `[u32_le, pkt]` framing.
pub fn unpack_vorbis_headers_blob(blob: &[u8]) -> Result<VorbisHeaderPackets, i32> {
    if blob.is_empty() || blob.len() > MAX_VORBIS_HEADER_BYTES * 2 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    if blob[0] == 2 {
        let mut pos = 1usize;
        let mut sizes = [0usize; 2];
        for size in &mut sizes {
            let mut acc = 0usize;
            loop {
                let &b = blob.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                pos += 1;
                acc = acc
                    .checked_add(usize::from(b))
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if b < 255 {
                    break;
                }
            }
            *size = acc;
        }
        let p0_end = pos
            .checked_add(sizes[0])
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let p1_end = p0_end
            .checked_add(sizes[1])
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if p1_end > blob.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let p0 = blob[pos..p0_end].to_vec();
        let p1 = blob[p0_end..p1_end].to_vec();
        let p2 = blob[p1_end..].to_vec();
        if p0.starts_with(b"\x01vorbis")
            && p1.starts_with(b"\x03vorbis")
            && p2.starts_with(b"\x05vorbis")
        {
            return Ok((p0, p1, p2));
        }
    }

    if blob.len() >= 12 {
        let l0 = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if let Some(p0_end) = 4usize.checked_add(l0) {
            if let Some(p1_start) = p0_end.checked_add(4) {
                if p1_start <= blob.len() {
                    let l1 = u32::from_le_bytes([
                        blob[p0_end],
                        blob[p0_end + 1],
                        blob[p0_end + 2],
                        blob[p0_end + 3],
                    ]) as usize;
                    if let Some(p1_end) = p1_start.checked_add(l1) {
                        if let Some(p2_start) = p1_end.checked_add(4) {
                            if p2_start <= blob.len() {
                                let l2 = u32::from_le_bytes([
                                    blob[p1_end],
                                    blob[p1_end + 1],
                                    blob[p1_end + 2],
                                    blob[p1_end + 3],
                                ]) as usize;
                                if p2_start.checked_add(l2) == Some(blob.len()) {
                                    let p0 = blob[4..p0_end].to_vec();
                                    let p1 = blob[p1_start..p1_end].to_vec();
                                    let p2 = blob[p2_start..].to_vec();
                                    if p0.starts_with(b"\x01vorbis")
                                        && p1.starts_with(b"\x03vorbis")
                                        && p2.starts_with(b"\x05vorbis")
                                    {
                                        return Ok((p0, p1, p2));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

// ---- Fast O(N log N) Vorbis I IMDCT & Window ----

fn radix2_fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    debug_assert_eq!(n, im.len());
    if n <= 1 {
        return;
    }
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    // Cooley-Tukey butterflies (forward FFT: exp(-i * 2*pi*k*n / N))
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let vr = re[i + k + half];
                let vi = im[i + k + half];
                let t_re = vr * w_re - vi * w_im;
                let t_im = vr * w_im + vi * w_re;
                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes the Vorbis I inverse MDCT of length `n` from `n/2` spectral bins (`spec`).
///
/// Matches the exact Vorbis I specification formula:
/// `y[j] = sum_{k=0..n/2} X[k] * cos((2*pi/n) * (j + 0.5 + n/4) * (k + 0.5))`.
#[must_use]
pub fn vorbis_imdct(spec: &[f64]) -> Vec<f64> {
    let m = spec.len(); // N / 2
    let Some(n) = m.checked_mul(2) else {
        return Vec::new();
    };
    if n < 8 || !n.is_power_of_two() {
        return vec![0.0; n];
    }
    let q = m / 2; // N / 4

    // Pack into Q-point complex array and compute DCT-IV of length M via Q-point FFT.
    let mut re = Vec::with_capacity(q);
    let mut im = Vec::with_capacity(q);
    let scale = PI / (2.0 * (q as f64));
    for r in 0..q {
        let a = spec[2 * r];
        let b = spec[m - 1 - 2 * r];
        let theta = -((r as f64) + 0.25) * scale;
        let c = theta.cos();
        let s = theta.sin();
        re.push(a * c - b * s);
        im.push(a * s + b * c);
    }

    radix2_fft(&mut re, &mut im);

    let mut z = vec![0.0f64; m];
    for p in 0..q {
        let theta = -(p as f64) * scale;
        let c = theta.cos();
        let s = theta.sin();
        let wr = re[p] * c - im[p] * s;
        let wi = re[p] * s + im[p] * c;
        z[2 * p] = wr;
        z[m - 1 - 2 * p] = -wi;
    }

    // Unfold DCT-IV z[0..M] into IMDCT y[0..N].
    let mut y = vec![0.0f64; n];
    y[..q].copy_from_slice(&z[q..(q + q)]);
    for j in q..(3 * q) {
        y[j] = -z[3 * q - 1 - j];
    }
    for j in (3 * q)..n {
        y[j] = -z[j - 3 * q];
    }
    y
}

fn vorbis_window_slope(idx: usize, len: usize, rising: bool) -> f64 {
    let x = ((idx as f64) + 0.5) / (len as f64) * (PI * 0.5);
    let inner = if rising { x.sin() } else { x.cos() };
    (PI * 0.5 * inner * inner).sin()
}

fn apply_vorbis_window(
    y: &mut [f64],
    n: usize,
    b0: usize,
    blockflag: bool,
    prev_window_flag: bool,
    next_window_flag: bool,
) {
    let left_start = if blockflag && !prev_window_flag {
        n / 4 - b0 / 4
    } else {
        0
    };
    let left_end = if blockflag && !prev_window_flag {
        n / 4 + b0 / 4
    } else {
        n / 2
    };
    let left_n = left_end - left_start;

    let right_start = if blockflag && !next_window_flag {
        3 * n / 4 - b0 / 4
    } else {
        n / 2
    };
    let right_end = if blockflag && !next_window_flag {
        3 * n / 4 + b0 / 4
    } else {
        n
    };
    let right_n = right_end - right_start;

    y[..left_start].fill(0.0);
    for (idx, val) in y[left_start..left_end].iter_mut().enumerate() {
        *val *= vorbis_window_slope(idx, left_n, true);
    }
    for (idx, val) in y[right_start..right_end].iter_mut().enumerate() {
        *val *= vorbis_window_slope(idx, right_n, false);
    }
    y[right_end..n].fill(0.0);
}

// ---- Stateful Vorbis I Decoder ----

/// Stateful pure-Rust Vorbis I decoder (maintains overlap-add state across packets).
#[derive(Debug, Clone)]
pub struct VorbisDecoder {
    headers: Arc<VorbisHeaders>,
    prev_right: Vec<Vec<f64>>,
    prev_n: usize,
    has_prev: bool,
}

impl VorbisDecoder {
    /// Creates a new Vorbis I decoder from parsed 3-packet headers.
    #[must_use]
    pub fn new(headers: Arc<VorbisHeaders>) -> Self {
        let ch = usize::from(headers.id.channels).min(usize::from(MAX_VORBIS_CHANNELS));
        Self {
            headers,
            prev_right: vec![Vec::new(); ch],
            prev_n: 0,
            has_prev: false,
        }
    }

    /// Returns a reference to the parsed headers.
    #[must_use]
    pub fn headers(&self) -> &Arc<VorbisHeaders> {
        &self.headers
    }

    /// Resets the overlap-add buffer (used on stream flush or seek).
    pub fn reset(&mut self) {
        for ch_buf in &mut self.prev_right {
            ch_buf.clear();
        }
        self.prev_n = 0;
        self.has_prev = false;
    }

    /// Decodes a single Vorbis I audio packet into interleaved `f64` PCM (`[-1.0, 1.0]` nominal).
    ///
    /// Note: The very first audio packet initializes the overlap-add state and returns an empty `Vec`.
    pub fn decode_packet_f64(&mut self, pkt: &[u8]) -> Result<Vec<f64>, i32> {
        let mut br = VorbisBitReader::new(pkt);
        let pkt_type = br.read_bit_eop().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if pkt_type != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mode_bits = u32::from(vorbis_ilog((self.headers.modes.len() as i32) - 1));
        let mode_idx = br
            .read_bits_eop(mode_bits)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as usize;
        let mode = self
            .headers
            .modes
            .get(mode_idx)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        const MAX_VORBIS_BLOCKSIZE: usize = 8192;
        let b0 = self.headers.id.blocksize_0;
        let b1 = self.headers.id.blocksize_1;
        if !(64..=MAX_VORBIS_BLOCKSIZE).contains(&b0)
            || !b0.is_power_of_two()
            || !(b0..=MAX_VORBIS_BLOCKSIZE).contains(&b1)
            || !b1.is_power_of_two()
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let n = if mode.blockflag { b1 } else { b0 };
        let n2 = n / 2;

        let (prev_window_flag, next_window_flag) = if mode.blockflag {
            let pw = br.read_bit_eop().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            let nw = br.read_bit_eop().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            (pw, nw)
        } else {
            (false, false)
        };

        let mapping = self
            .headers
            .mappings
            .get(mode.mapping)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let channels = usize::from(self.headers.id.channels);
        if channels == 0
            || channels > usize::from(MAX_VORBIS_CHANNELS)
            || mapping.mux.len() != channels
            || self.prev_right.len() != channels
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        // 1. Floor decode per channel
        let mut no_residue = vec![false; channels];
        let mut floor_curves: Vec<Option<Vec<i32>>> = vec![None; channels];
        for ch in 0..channels {
            let submap_idx = mapping.mux[ch];
            let floor_idx = mapping.submaps[submap_idx].floor;
            let curve =
                self.headers.floors[floor_idx].decode_curve(&mut br, &self.headers.codebooks, n2);
            if curve.is_none() {
                no_residue[ch] = true;
            }
            floor_curves[ch] = curve;
        }

        // 2. Nonzero vector propagate across coupled channels
        for step in &mapping.coupling {
            if !no_residue[step.magnitude] || !no_residue[step.angle] {
                no_residue[step.magnitude] = false;
                no_residue[step.angle] = false;
            }
        }

        // 3. Residue decode per submap
        let mut residue_vecs = vec![vec![0.0f64; n2]; channels];
        for (sub_idx, submap) in mapping.submaps.iter().enumerate() {
            let mut ch_list = Vec::new();
            let mut do_not_decode = Vec::new();
            for (ch, &mux_sub) in mapping.mux.iter().enumerate() {
                if mux_sub == sub_idx {
                    ch_list.push(ch);
                    do_not_decode.push(no_residue[ch]);
                }
            }
            self.headers.residues[submap.residue].decode_into(
                &mut br,
                &self.headers.codebooks,
                &ch_list,
                &do_not_decode,
                n2,
                &mut residue_vecs,
            );
        }

        // 4. Inverse polar coupling (reverse order)
        for step in mapping.coupling.iter().rev() {
            if step.magnitude >= channels || step.angle >= channels || step.magnitude == step.angle
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let (left, right) = if step.magnitude < step.angle {
                let (a, b) = residue_vecs.split_at_mut(step.angle);
                (&mut a[step.magnitude], &mut b[0])
            } else {
                let (a, b) = residue_vecs.split_at_mut(step.magnitude);
                (&mut b[0], &mut a[step.angle])
            };
            for i in 0..n2 {
                let m = left[i];
                let a = right[i];
                let (new_m, new_a) = if m > 0.0 {
                    if a > 0.0 {
                        (m, m - a)
                    } else {
                        (m + a, m)
                    }
                } else if a > 0.0 {
                    (m, m + a)
                } else {
                    (m - a, m)
                };
                left[i] = new_m;
                right[i] = new_a;
            }
        }

        // 5. Dot product (floor * residue) + IMDCT + Vorbis window
        let db_lut = floor1_from_db_lookup();
        let mut time_channels = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mut spec = vec![0.0f64; n2];
            if !no_residue[ch] {
                if let Some(curve) = &floor_curves[ch] {
                    for i in 0..n2 {
                        let c_idx = curve[i].clamp(0, 255) as usize;
                        spec[i] = residue_vecs[ch][i] * f64::from(db_lut[c_idx]);
                    }
                }
            }
            let mut pcm = vorbis_imdct(&spec);
            apply_vorbis_window(
                &mut pcm,
                n,
                self.headers.id.blocksize_0,
                mode.blockflag,
                prev_window_flag,
                next_window_flag,
            );
            time_channels.push(pcm);
        }

        // 6. Overlap-add with previous packet's right half
        if !self.has_prev {
            for (ch, ch_pcm) in time_channels.iter().enumerate() {
                self.prev_right[ch].clear();
                self.prev_right[ch].extend_from_slice(&ch_pcm[n2..n]);
            }
            self.prev_n = n;
            self.has_prev = true;
            return Ok(Vec::new());
        }

        let prev_n = self.prev_n;
        let out_frames = prev_n / 4 + n / 4;
        let prev_unoverlap = if prev_n > n { prev_n / 4 - n / 4 } else { 0 };
        let cur_skip = if n > prev_n { n / 4 - prev_n / 4 } else { 0 };
        let overlap_len = prev_n.min(n) / 2;

        let out_len = out_frames.checked_mul(channels).ok_or(E_OUTOFMEMORY)?;
        let mut interleaved = vec![0.0f64; out_len];
        for ch in 0..channels {
            let prev_r = &self.prev_right[ch];
            let cur_l = &time_channels[ch][..n2];
            let mut out_pos = 0usize;

            for &s in prev_r.iter().take(prev_unoverlap) {
                interleaved[out_pos * channels + ch] = s;
                out_pos += 1;
            }
            for i in 0..overlap_len {
                let ps = prev_r.get(prev_unoverlap + i).copied().unwrap_or(0.0);
                let cs = cur_l.get(cur_skip + i).copied().unwrap_or(0.0);
                interleaved[out_pos * channels + ch] = ps + cs;
                out_pos += 1;
            }
            for &s in cur_l.iter().skip(cur_skip + overlap_len) {
                if out_pos < out_frames {
                    interleaved[out_pos * channels + ch] = s;
                    out_pos += 1;
                }
            }

            self.prev_right[ch].clear();
            self.prev_right[ch].extend_from_slice(&time_channels[ch][n2..n]);
        }
        for s in &mut interleaved {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        self.prev_n = n;

        Ok(interleaved)
    }

    /// Decodes a Vorbis I audio packet directly into little-endian PCM16 or Float32 bytes.
    pub fn decode_packet_bytes(
        &mut self,
        pkt: &[u8],
        out_fmt: VorbisOutputFormat,
    ) -> Result<Vec<u8>, i32> {
        if out_fmt == VorbisOutputFormat::NativeVorbis {
            return Ok(pkt.to_vec());
        }
        let samples = self.decode_packet_f64(pkt)?;
        Ok(encode_vorbis_pcm_f64(&samples, out_fmt))
    }
}

/// Converts normalized `[-1.0, 1.0]` `f64` samples into little-endian PCM16 or Float32 bytes.
#[must_use]
pub fn encode_vorbis_pcm_f64(samples: &[f64], out_fmt: VorbisOutputFormat) -> Vec<u8> {
    match out_fmt {
        VorbisOutputFormat::Pcm16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let v16 = if s.is_finite() {
                    (s * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
                } else {
                    0i16
                };
                out.extend_from_slice(&v16.to_le_bytes());
            }
            out
        }
        VorbisOutputFormat::Float32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                let v32 = if s.is_finite() {
                    (s as f32).clamp(-1.0, 1.0)
                } else {
                    0.0f32
                };
                out.extend_from_slice(&v32.to_le_bytes());
            }
            out
        }
        VorbisOutputFormat::NativeVorbis => Vec::new(),
    }
}

/// Sample table entry for an Ogg Vorbis audio packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VorbisSampleIndex {
    pub offset: usize,
    pub size: usize,
    pub start_sample: u64,
    pub sample_count: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
}

/// Decodes an Ogg Vorbis sample at `cursor` (using pre-roll after a seek, or passthrough for `NativeVorbis`).
pub fn decode_ogg_vorbis_sample(
    headers: &Arc<VorbisHeaders>,
    packet_arena: &[u8],
    samples: &[VorbisSampleIndex],
    cursor: usize,
    out_fmt: VorbisOutputFormat,
    decoder_cache: &mut Option<(usize, VorbisDecoder)>,
) -> Result<(Vec<u8>, i64, i64, usize), i32> {
    let smp = samples.get(cursor).ok_or(MF_E_END_OF_STREAM)?;
    if out_fmt == VorbisOutputFormat::NativeVorbis {
        let end = smp
            .offset
            .checked_add(smp.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let bytes = packet_arena
            .get(smp.offset..end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        return Ok((
            bytes.to_vec(),
            smp.timestamp_100ns,
            smp.duration_100ns,
            cursor + 1,
        ));
    }

    let need_init = decoder_cache
        .as_ref()
        .map_or(true, |(expected, _)| *expected != cursor);
    if need_init {
        let mut dec = VorbisDecoder::new(headers.clone());
        if cursor > 0 {
            let pre = &samples[cursor - 1];
            let pre_end = pre
                .offset
                .checked_add(pre.size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let pre_bytes = packet_arena
                .get(pre.offset..pre_end)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let _ = dec.decode_packet_f64(pre_bytes)?;
        }
        *decoder_cache = Some((cursor, dec));
    }

    let Some((expected, dec)) = decoder_cache.as_mut() else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    let channels = usize::from(headers.id.channels);
    let mut idx = cursor;
    loop {
        let cur = samples.get(idx).ok_or(MF_E_END_OF_STREAM)?;
        let cur_end = cur
            .offset
            .checked_add(cur.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let cur_bytes = packet_arena
            .get(cur.offset..cur_end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let mut f64_pcm = dec.decode_packet_f64(cur_bytes)?;
        if f64_pcm.is_empty() {
            if idx + 1 < samples.len() {
                idx += 1;
                continue;
            }
            *expected = idx + 1;
            return Err(MF_E_END_OF_STREAM);
        }
        if cur.sample_count > 0 {
            if let Some(max_len) = cur.sample_count.checked_mul(channels) {
                if f64_pcm.len() > max_len {
                    f64_pcm.truncate(max_len);
                }
            }
        }
        *expected = idx + 1;
        return Ok((
            encode_vorbis_pcm_f64(&f64_pcm, out_fmt),
            cur.timestamp_100ns,
            cur.duration_100ns,
            idx + 1,
        ));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct VorbisBitWriter {
        bytes: Vec<u8>,
        cur_byte: u8,
        bit_pos: u8,
    }

    impl VorbisBitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur_byte: 0,
                bit_pos: 0,
            }
        }

        fn write_bits(&mut self, val: u32, n: u32) {
            for i in 0..n {
                let bit = ((val >> i) & 1) as u8;
                self.cur_byte |= bit << self.bit_pos;
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur_byte);
                    self.cur_byte = 0;
                    self.bit_pos = 0;
                }
            }
        }

        fn write_bytes(&mut self, data: &[u8]) {
            for &b in data {
                self.write_bits(u32::from(b), 8);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bit_pos > 0 {
                self.bytes.push(self.cur_byte);
            }
            self.bytes
        }
    }

    fn float32_pack_simple(val: f64) -> u32 {
        if val == 0.0 {
            return 0;
        }
        let sign = if val < 0.0 { 0x8000_0000u32 } else { 0u32 };
        let abs = val.abs();
        let exp = (abs.log2().floor() as i32) - 20;
        let mant = (abs * 2.0_f64.powi(-exp)).round() as u32;
        let biased_exp = (exp + 788) as u32;
        sign | ((biased_exp & 0x3FF) << 21) | (mant & 0x1F_FFFF)
    }

    pub(crate) fn build_test_vorbis_headers(
        channels: u16,
        sample_rate: u32,
        bs0_exp: u8,
        bs1_exp: u8,
        coupled: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // 1. Identification header
        let mut id = Vec::with_capacity(30);
        id.extend_from_slice(b"\x01vorbis");
        id.extend_from_slice(&0u32.to_le_bytes());
        id.push(channels as u8);
        id.extend_from_slice(&sample_rate.to_le_bytes());
        id.extend_from_slice(&0i32.to_le_bytes());
        id.extend_from_slice(&128_000i32.to_le_bytes());
        id.extend_from_slice(&0i32.to_le_bytes());
        id.push((bs1_exp << 4) | (bs0_exp & 0x0F));
        id.push(0x01);

        // 2. Comment header
        let mut cmt = VorbisBitWriter::new();
        cmt.write_bytes(b"\x03vorbis");
        cmt.write_bits(2, 32);
        cmt.write_bytes(b"AL");
        cmt.write_bits(1, 32);
        cmt.write_bits(8, 32);
        cmt.write_bytes(b"TEST=123");
        cmt.write_bits(1, 1);
        let comment = cmt.finish();

        // 3. Setup header:
        // Book 0: 4-entry ordered codebook (len 2 each: 00, 01, 10, 11), lookup_type = 0 (scalar for floor/class)
        // Book 1: 4-entry ordered codebook (len 2 each), dim = 4, lookup_type = 1, quant values [0, 1] -> [0.0, 0.5]
        let mut st = VorbisBitWriter::new();
        st.write_bytes(b"\x05vorbis");
        st.write_bits(1, 8); // 2 codebooks

        // Codebook 0
        st.write_bits(0x564342, 24);
        st.write_bits(1, 16); // dim=1
        st.write_bits(4, 24); // entries=4
        st.write_bits(1, 1); // ordered=1
        st.write_bits(1, 5); // cur_len=2
        st.write_bits(4, 3); // number=4 (ilog(4)=3 bits)
        st.write_bits(0, 4); // lookup_type=0

        // Codebook 1 (VQ lookup_type=1, dim=4, 16 entries with len=4 each, lookup_values=2 -> 0.0 or 0.25)
        st.write_bits(0x564342, 24);
        st.write_bits(4, 16); // dim=4
        st.write_bits(16, 24); // entries=16
        st.write_bits(1, 1); // ordered=1
        st.write_bits(3, 5); // cur_len=4
        st.write_bits(16, 5); // number=16 (ilog(16)=5 bits)
        st.write_bits(1, 4); // lookup_type=1
        st.write_bits(float32_pack_simple(0.0), 32); // min=0.0
        st.write_bits(float32_pack_simple(0.25), 32); // delta=0.25
        st.write_bits(0, 4); // value_bits=1
        st.write_bits(0, 1); // sequence_p=0
        st.write_bits(0, 1); // mult[0]=0 -> 0.0
        st.write_bits(1, 1); // mult[1]=1 -> 0.25

        // Time domain transforms
        st.write_bits(0, 6); // 1 transform
        st.write_bits(0, 16);

        // Floor 1 (1 floor, 1 partition of class 0 with dim=1, 0 subclasses, book=0, rangebits=6 -> x_list=[0, 64, 32])
        st.write_bits(0, 6); // 1 floor
        st.write_bits(1, 16); // floor_type=1
        st.write_bits(1, 5); // partitions=1
        st.write_bits(0, 4); // partition_class_list[0]=0
        st.write_bits(0, 3); // class 0 dim=1
        st.write_bits(0, 2); // subclasses=0
        st.write_bits(0, 8); // subclass_book[0]=1 -> book 0
        st.write_bits(0, 2); // multiplier=1 (range=256)
        st.write_bits(6, 4); // rangebits=6 (x1=64)
        st.write_bits(32, 6); // x_list[2]=32

        // Residue (1 residue, type = 2 if coupled else 1, begin=0, end=64, partition_size=8, classifications=1, classbook=0)
        st.write_bits(0, 6); // 1 residue
        st.write_bits(if coupled { 2 } else { 1 }, 16);
        st.write_bits(0, 24); // begin=0
        st.write_bits(64, 24); // end=64
        st.write_bits(7, 24); // partition_size=8
        st.write_bits(0, 6); // classifications=1
        st.write_bits(0, 8); // classbook=0
        st.write_bits(1, 3); // cascade[0] low_bits = 0b001 (pass 0 active)
        st.write_bits(0, 1); // bitflag = 0
        st.write_bits(1, 8); // book for class 0, pass 0 = codebook 1

        // Mapping 0
        st.write_bits(0, 6); // 1 mapping
        st.write_bits(0, 16); // mapping_type=0
        st.write_bits(0, 1); // submaps=1
        if coupled && channels >= 2 {
            st.write_bits(1, 1); // square_polar_flag=1
            st.write_bits(0, 8); // 1 coupling step
            let ch_bits = u32::from(vorbis_ilog((channels as i32) - 1));
            st.write_bits(0, ch_bits); // magnitude = ch 0
            st.write_bits(1, ch_bits); // angle = ch 1
        } else {
            st.write_bits(0, 1);
        }
        st.write_bits(0, 2); // reserved=0
        st.write_bits(0, 8); // time submap
        st.write_bits(0, 8); // floor 0
        st.write_bits(0, 8); // residue 0

        // Modes (2 modes: mode 0 = short block, mode 1 = long block)
        st.write_bits(1, 6); // 2 modes
        st.write_bits(0, 1); // mode 0: short
        st.write_bits(0, 16);
        st.write_bits(0, 16);
        st.write_bits(0, 8);
        st.write_bits(1, 1); // mode 1: long
        st.write_bits(0, 16);
        st.write_bits(0, 16);
        st.write_bits(0, 8);

        st.write_bits(1, 1); // framing bit
        let setup = st.finish();
        (id, comment, setup)
    }

    fn write_book0_sym(bw: &mut VorbisBitWriter, sym: u32) {
        // Codebook 0 has 4 entries with len 2: 00, 01, 10, 11 (MSB-first in tree = bit0 first).
        let code_msb = sym & 3;
        bw.write_bits((code_msb >> 1) & 1, 1);
        bw.write_bits(code_msb & 1, 1);
    }

    fn write_book1_sym(bw: &mut VorbisBitWriter, sym: u32) {
        // Codebook 1 has 16 entries with len 4 (MSB-first).
        for bit_idx in (0..4).rev() {
            bw.write_bits((sym >> bit_idx) & 1, 1);
        }
    }

    pub(crate) fn build_test_vorbis_audio_packet(
        long_block: bool,
        prev_window: bool,
        next_window: bool,
        channels: usize,
        silent: bool,
    ) -> Vec<u8> {
        let mut bw = VorbisBitWriter::new();
        bw.write_bits(0, 1); // audio packet type 0
        bw.write_bits(u32::from(long_block), 1); // mode 0 or 1
        if long_block {
            bw.write_bits(u32::from(prev_window), 1);
            bw.write_bits(u32::from(next_window), 1);
        }
        if silent {
            for _ in 0..channels {
                bw.write_bits(0, 1); // floor nonzero = 0
            }
        } else {
            // Non-zero floor on ch 0 (and ch 1 if stereo)
            for _ch in 0..channels {
                bw.write_bits(1, 1); // nonzero = 1
                bw.write_bits(220, 8); // y[0] = 220 (near full scale)
                bw.write_bits(220, 8); // y[1] = 220
                write_book0_sym(&mut bw, 0); // y[2] = 0 -> predicted 220
            }
            // Residue classword for partition 0..8 (class=0 via book0 sym 0)
            write_book0_sym(&mut bw, 0);
            if channels == 1 {
                // Type 1: 8 samples = 2 VQ vectors of dim 4. Entry 1 has mult[0]=1 (0.25)
                write_book1_sym(&mut bw, 1);
                write_book1_sym(&mut bw, 0);
            } else {
                // Type 2: 2 channels * 32 bins = 64; 1st partition (8 values) -> 2 VQ vectors
                // Entry 5 = 0b0101 -> mult[0]=1 (0.25 on ch0), mult[2]=1 (0.25 on ch0)
                write_book1_sym(&mut bw, 5);
                write_book1_sym(&mut bw, 0);
            }
        }
        bw.finish()
    }

    #[test]
    fn vorbis_spec_helpers_and_fromdb_lookup_match_spec() {
        assert_eq!(vorbis_ilog(-1), 0);
        assert_eq!(vorbis_ilog(0), 0);
        assert_eq!(vorbis_ilog(1), 1);
        assert_eq!(vorbis_ilog(2), 2);
        assert_eq!(vorbis_ilog(3), 2);
        assert_eq!(vorbis_ilog(4), 3);
        assert_eq!(vorbis_ilog(255), 8);

        // float32_unpack: mantissa=1, exp=788 => 1.0
        assert!((vorbis_float32_unpack(788 << 21 | 1) - 1.0).abs() < 1e-12);
        // sign=1, mantissa=2, exp=787 => -2 * 0.5 = -1.0
        assert!((vorbis_float32_unpack(0x8000_0000 | (787 << 21) | 2) + 1.0).abs() < 1e-12);

        assert_eq!(vorbis_lookup1_values(16, 4), 2);
        assert_eq!(vorbis_lookup1_values(15, 4), 1);
        assert_eq!(vorbis_lookup1_values(81, 4), 3);

        assert_eq!(vorbis_render_point(0, 10, 10, 30, 5), 20);
        assert_eq!(vorbis_render_point(0, 30, 10, 10, 5), 20);

        let mut curve = [0i32; 8];
        vorbis_render_line(0, 10, 4, 18, &mut curve);
        assert_eq!(&curve[0..4], &[10, 12, 14, 16]);

        let lut = floor1_from_db_lookup();
        assert!((lut[0] - 1.064_986_3e-7).abs() < 1e-12);
        assert!((lut[254] - 0.938_979_8).abs() < 1e-6);
        assert_eq!(lut[255], 1.0);
    }

    #[test]
    fn vorbis_codebook_huffman_and_vq_lookup_types_1_and_2() {
        // Canonical Huffman: lengths [2, 4, 4, 3, 2, 2] -> codewords 00, 0100, 0101, 011, 10, 11
        let cb1 = VorbisCodebook::from_lengths(
            4,
            &[2, 4, 4, 3, 2, 2],
            CodebookQuantConfig {
                lookup_type: 1,
                minimum_value: 1.0,
                delta_value: 0.5,
                sequence_p: true,
                lookup_values: 2,
                multiplicands: vec![1, 2],
            },
        )
        .expect("valid canonical codebook");
        // Stream: 0100 (sym 1), 011 (sym 3), 11 (sym 5) -> LSB-first bits: 0,1,0,0, 0,1,1, 1,1
        let mut bw = VorbisBitWriter::new();
        for bit in [0, 1, 0, 0, 0, 1, 1, 1, 1] {
            bw.write_bits(bit, 1);
        }
        let bytes = bw.finish();
        let mut br = VorbisBitReader::new(&bytes);
        assert_eq!(cb1.decode_scalar(&mut br), Some(1));
        assert_eq!(cb1.decode_scalar(&mut br), Some(3));
        assert_eq!(cb1.decode_scalar(&mut br), Some(5));

        // VQ type 1 with sequence_p=true: entry 1 -> [mult[1], mult[0], mult[0], mult[0]]
        // mult[1]=2 -> 1.0 + 0.5*2 = 2.0; mult[0]=1 -> 2.0 + 1.0 + 0.5 = 3.5; -> 5.0 -> 6.5
        let mut v = [0.0f64; 4];
        cb1.unpack_entry(1, &mut v);
        assert_eq!(v, [2.0, 3.5, 5.0, 6.5]);

        // VQ type 2 with sequence_p=false
        let cb2 = VorbisCodebook::from_lengths(
            2,
            &[1, 1],
            CodebookQuantConfig {
                lookup_type: 2,
                minimum_value: -1.0,
                delta_value: 0.25,
                sequence_p: false,
                lookup_values: 4,
                multiplicands: vec![0, 4, 8, 12],
            },
        )
        .expect("type 2 codebook");
        let mut v2 = [0.0f64; 2];
        cb2.unpack_entry(1, &mut v2);
        assert_eq!(v2, [1.0, 2.0]);
    }

    #[test]
    fn fast_imdct_matches_naive_spec_formula_across_blocksizes() {
        for n in [64usize, 128, 256, 512, 1024] {
            let m = n / 2;
            let spec: Vec<f64> = (0..m).map(|k| ((k as f64) * 0.37).sin() * 0.8).collect();
            let fast = vorbis_imdct(&spec);
            assert_eq!(fast.len(), n);
            let mut max_err = 0.0f64;
            for (j, &got) in fast.iter().enumerate() {
                let mut exact = 0.0f64;
                for (k, &xk) in spec.iter().enumerate() {
                    let angle = (2.0 * PI / (n as f64))
                        * ((j as f64) + 0.5 + (n as f64) / 4.0)
                        * ((k as f64) + 0.5);
                    exact += xk * angle.cos();
                }
                max_err = max_err.max((got - exact).abs());
            }
            assert!(
                max_err < 1e-10,
                "IMDCT mismatch for N={n}: max_err={max_err}"
            );
        }
        // Sanity check N=8192 (max Vorbis I blocksize)
        let fast8192 = vorbis_imdct(&vec![0.1; 4096]);
        assert_eq!(fast8192.len(), 8192);
        assert!(fast8192.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn vorbis_decoder_handles_silent_nonzero_coupled_and_mixed_block_overlap() {
        // Stereo coupled, blocksize_0=64 (2^6), blocksize_1=256 (2^8)
        let (id, comment, setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        let headers = Arc::new(VorbisHeaders::parse(&id, &comment, &setup).expect("parse headers"));
        assert_eq!(headers.id.channels, 2);
        assert_eq!(headers.id.sample_rate, 44_100);
        assert_eq!(headers.id.blocksize_0, 64);
        assert_eq!(headers.id.blocksize_1, 256);
        assert_eq!(headers.comment.vendor, "AL");
        assert_eq!(headers.comment.comments, vec!["TEST=123"]);

        let mut dec = VorbisDecoder::new(headers.clone());

        // Packet 0: short block (64), non-zero -> primes overlap buffer, outputs 0 samples
        let p0 = build_test_vorbis_audio_packet(false, false, false, 2, false);
        assert_eq!(headers.packet_blocksize(&p0), Some(64));
        let out0 = dec.decode_packet_f64(&p0).expect("decode p0");
        assert!(out0.is_empty());

        // Packet 1: long block (256), prev=short, next=long -> outputs (64/4 + 256/4) = 80 frames (160 stereo samples)
        let p1 = build_test_vorbis_audio_packet(true, false, true, 2, false);
        assert_eq!(headers.packet_blocksize(&p1), Some(256));
        let out1 = dec.decode_packet_f64(&p1).expect("decode p1");
        assert_eq!(out1.len(), 80 * 2);
        assert!(out1.iter().all(|v| v.is_finite()));
        assert!(
            out1.iter().any(|v| v.abs() > 1e-4),
            "expected non-silent output"
        );

        // Packet 2: long block (256), prev=long, next=short -> outputs (256/4 + 256/4) = 128 frames
        let p2 = build_test_vorbis_audio_packet(true, true, false, 2, false);
        let out2 = dec.decode_packet_f64(&p2).expect("decode p2");
        assert_eq!(out2.len(), 128 * 2);
        assert!(out2.iter().all(|v| v.is_finite()));

        // Packet 3: short block (64), silent -> outputs (256/4 + 64/4) = 80 frames
        let p3 = build_test_vorbis_audio_packet(false, false, false, 2, true);
        let out3 = dec.decode_packet_f64(&p3).expect("decode p3");
        assert_eq!(out3.len(), 80 * 2);
        assert!(out3.iter().all(|v| v.is_finite()));

        // Verify mono uncoupled Residue Type 1 as well
        let (mid, mcmt, msetup) = build_test_vorbis_headers(1, 48_000, 6, 7, false);
        let mhdr = Arc::new(VorbisHeaders::parse(&mid, &mcmt, &msetup).expect("mono headers"));
        let mut mdec = VorbisDecoder::new(mhdr);
        let mp0 = build_test_vorbis_audio_packet(false, false, false, 1, false);
        let mp1 = build_test_vorbis_audio_packet(false, false, false, 1, false);
        assert!(mdec.decode_packet_f64(&mp0).unwrap().is_empty());
        let mout = mdec.decode_packet_f64(&mp1).unwrap();
        assert_eq!(mout.len(), 32);
        assert!(mout.iter().any(|v| v.abs() > 1e-4));

        // Verify Xiph header packing round-trip
        let packed = pack_vorbis_xiph_headers(&id, &comment, &setup).expect("pack");
        let (u0, u1, u2) = unpack_vorbis_headers_blob(&packed).expect("unpack");
        assert_eq!(u0, id);
        assert_eq!(u1, comment);
        assert_eq!(u2, setup);
    }

    #[test]
    fn vorbis_rejects_malformed_headers_blocksizes_codebooks_and_framing_with_zero_panics() {
        let (mut id, mut cmt, mut setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);

        // 1. Truncated identification header
        assert_eq!(
            parse_vorbis_id_header(&id[..20]),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        // 2. Bad framing bit in identification header
        id[29] = 0;
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[29] = 1;
        // 3. Invalid blocksize (blocksize_0 > blocksize_1, or out of 6..=13)
        id[28] = (6 << 4) | 8;
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[28] = (14 << 4) | 6;
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[28] = (8 << 4) | 6;

        // 4. Bad framing bit in comment header
        let last = cmt.len() - 1;
        cmt[last] = 0;
        assert_eq!(
            parse_vorbis_comment_header(&cmt),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        let (_, good_cmt, _) = build_test_vorbis_headers(2, 44_100, 6, 8, true);

        // 5. Truncated setup header
        assert_eq!(
            VorbisHeaders::parse(&id, &good_cmt, &setup[..12]),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // 6. Excessive codebook entries (> MAX_CODEBOOK_ENTRIES)
        let mut huge_cb = VorbisBitWriter::new();
        huge_cb.write_bytes(b"\x05vorbis");
        huge_cb.write_bits(0, 8);
        huge_cb.write_bits(0x564342, 24);
        huge_cb.write_bits(4, 16);
        huge_cb.write_bits(0x00FF_FFFF, 24);
        assert_eq!(
            VorbisHeaders::parse(&id, &good_cmt, &huge_cb.finish()),
            Err(E_OUTOFMEMORY)
        );

        // 7. Bad setup framing bit
        let slen = setup.len();
        setup[slen - 1] = 0;
        assert!(VorbisHeaders::parse(&id, &good_cmt, &setup).is_err());

        // 8. Truncated audio packet does not panic
        let (id2, cmt2, setup2) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        let hdrs = Arc::new(VorbisHeaders::parse(&id2, &cmt2, &setup2).unwrap());
        let mut dec = VorbisDecoder::new(hdrs);
        assert!(dec.decode_packet_f64(&[]).is_err());
        assert!(dec.decode_packet_f64(&[0x01]).is_err()); // packet type 1
                                                          // Truncated audio packet after mode byte returns cleanly without panic
        let _ = dec.decode_packet_f64(&[0x00, 0x01]);
    }

    #[test]
    fn vorbis_edge_cases_neighbors_render_headers_and_sample_bounds() {
        // Out-of-bounds neighbor lookups return 0 cleanly.
        assert_eq!(vorbis_low_neighbor(&[], 0), 0);
        assert_eq!(vorbis_low_neighbor(&[0, 64], 10), 0);
        assert_eq!(vorbis_high_neighbor(&[], 0), 0);
        assert_eq!(vorbis_high_neighbor(&[0, 64], 10), 0);

        // Extreme i32 values in render_point and render_line do not overflow or panic.
        let _ = vorbis_render_point(i32::MIN, i32::MIN, i32::MAX, i32::MAX, 0);
        let _ = vorbis_render_point(i32::MAX, i32::MAX, i32::MIN, i32::MIN, i32::MIN);
        let mut curve = [0i32; 8];
        vorbis_render_line(0, i32::MIN, 7, i32::MAX, &mut curve);
        vorbis_render_line(i32::MIN, 0, i32::MAX, 10, &mut curve);
        vorbis_render_line(5, 10, 5, 20, &mut []);

        // Non-power-of-two / tiny IMDCT lengths return cleanly.
        assert!(vorbis_imdct(&[]).is_empty());
        assert_eq!(vorbis_imdct(&[1.0; 3]).len(), 6);

        // Identification header rejections.
        let (mut id, cmt, setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        id[7] = 1; // version != 0
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[7] = 0;
        id[11] = 0; // channels == 0
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[11] = 9; // channels > MAX_VORBIS_CHANNELS
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        id[11] = 2;
        id[12..16].copy_from_slice(&0u32.to_le_bytes()); // sample_rate == 0
        assert_eq!(
            parse_vorbis_id_header(&id),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // Comment header huge vendor_len and comment_count rejections.
        let mut bad_cmt = b"\x03vorbis".to_vec();
        bad_cmt.extend_from_slice(&u32::MAX.to_le_bytes());
        bad_cmt.extend_from_slice(&[0u8; 8]);
        assert_eq!(
            parse_vorbis_comment_header(&bad_cmt),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        let mut huge_cnt = b"\x03vorbis".to_vec();
        huge_cnt.extend_from_slice(&0u32.to_le_bytes());
        huge_cnt.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_cnt.extend_from_slice(&[0u8; 8]);
        assert_eq!(parse_vorbis_comment_header(&huge_cnt), Err(E_OUTOFMEMORY));

        // unpack_vorbis_headers_blob edge cases.
        assert_eq!(
            unpack_vorbis_headers_blob(&[]),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        let mut bad_u32_blob = Vec::new();
        bad_u32_blob.extend_from_slice(&1u32.to_le_bytes());
        bad_u32_blob.push(0);
        bad_u32_blob.extend_from_slice(&1u32.to_le_bytes());
        bad_u32_blob.push(0);
        bad_u32_blob.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            unpack_vorbis_headers_blob(&bad_u32_blob),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // decode_ogg_vorbis_sample bounds checks (overflow & out-of-range slice).
        let (good_id, good_cmt, good_setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        let hdrs = Arc::new(VorbisHeaders::parse(&good_id, &good_cmt, &good_setup).unwrap());
        let bad_samples = [VorbisSampleIndex {
            offset: usize::MAX - 2,
            size: 16,
            start_sample: 0,
            sample_count: 64,
            timestamp_100ns: 0,
            duration_100ns: 1000,
        }];
        let mut cache = None;
        assert_eq!(
            decode_ogg_vorbis_sample(
                &hdrs,
                &[0u8; 8],
                &bad_samples,
                0,
                VorbisOutputFormat::NativeVorbis,
                &mut cache,
            ),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            decode_ogg_vorbis_sample(
                &hdrs,
                &[0u8; 8],
                &bad_samples,
                0,
                VorbisOutputFormat::Pcm16,
                &mut cache,
            ),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // encode_vorbis_pcm_f64 sanitizes NaN / Inf to 0.
        let encoded_i16 = encode_vorbis_pcm_f64(
            &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5],
            VorbisOutputFormat::Pcm16,
        );
        assert_eq!(&encoded_i16[0..6], &[0, 0, 0, 0, 0, 0]);
        let encoded_f32 = encode_vorbis_pcm_f64(
            &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            VorbisOutputFormat::Float32,
        );
        assert_eq!(encoded_f32, vec![0u8; 12]);

        let _ = (cmt, setup);
    }

    #[test]
    fn vorbis_malformed_fuzz_1000_iterations_no_panic() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let (base_id, base_cmt, base_setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        let valid_hdrs = Arc::new(VorbisHeaders::parse(&base_id, &base_cmt, &base_setup).unwrap());
        let base_pkt = build_test_vorbis_audio_packet(true, false, true, 2, false);
        let mut dec = VorbisDecoder::new(valid_hdrs.clone());

        for i in 0..1_000usize {
            let mut buf = vec![0u8; (next_u64() as usize) % 96];
            for b in &mut buf {
                *b = next_u64() as u8;
            }

            let _ = parse_vorbis_id_header(&buf);
            let _ = parse_vorbis_comment_header(&buf);
            let _ = unpack_vorbis_headers_blob(&buf);
            let _ = VorbisHeaders::parse(&base_id, &base_cmt, &buf);

            // Also mutate copies of the valid setup header and packet.
            let mut mut_setup = base_setup.clone();
            let flips = 1 + ((next_u64() as usize) % 4);
            for _ in 0..flips {
                let idx = (next_u64() as usize) % mut_setup.len();
                mut_setup[idx] ^= next_u64() as u8;
            }
            if i % 3 == 0 && mut_setup.len() > 8 {
                let trunc = (next_u64() as usize) % mut_setup.len();
                mut_setup.truncate(trunc);
            }
            let _ = VorbisHeaders::parse(&base_id, &base_cmt, &mut_setup);

            let mut mut_pkt = if i % 2 == 0 {
                base_pkt.clone()
            } else {
                buf.clone()
            };
            if !mut_pkt.is_empty() {
                let idx = (next_u64() as usize) % mut_pkt.len();
                mut_pkt[idx] ^= next_u64() as u8;
            }
            let _ = valid_hdrs.packet_blocksize(&mut_pkt);
            if let Ok(samples) = dec.decode_packet_f64(&mut_pkt) {
                assert!(
                    samples.iter().all(|s| s.is_finite()),
                    "non-finite sample at iteration {i}"
                );
            }
            if i % 16 == 0 {
                dec.reset();
            }
        }
    }
}
