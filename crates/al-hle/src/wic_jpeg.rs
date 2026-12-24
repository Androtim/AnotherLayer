//! Pure-Rust baseline JPEG (ITU-T T.81 `SOF0`) decoder for WIC (`windowscodecs.dll`).
//!
//! Supports 8-bit baseline sequential DCT (`SOF0`):
//! - 1-component grayscale (`8bppGray`)
//! - 3-component YCbCr (`24bppRGB`, including 4:4:4, 4:2:2, and 4:2:0 subsampling)
//! - 8-bit and 16-bit quantization tables (`DQT`)
//! - DC/AC canonical Huffman tables (`DHT`)
//! - Restart intervals (`DRI` + `RST0..RST7`) and `0xFF 0x00` byte stuffing
//! - Safe skipping of `APPn` / `COM` metadata markers
//! - Strict dimension and allocation bounds matching `wic_com.rs`

use crate::wic_com::{
    validate_image_dims, DecodedImage, WicPixelFormat, GUID_CONTAINER_FORMAT_JPEG,
    WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE, WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT,
};
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::OnceLock;

/// Zig-zag scan order mapping scan index `k` (`0..64`) to natural row-major 8x8 index.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Copy)]
struct JpegComponent {
    id: u8,
    h_samp: u8,
    v_samp: u8,
    quant_id: u8,
}

#[derive(Clone)]
struct JpegHuffman {
    counts: [u16; 17],
    symbols: Vec<u8>,
}

impl JpegHuffman {
    fn build(counts_in: &[u8; 16], symbols: Vec<u8>) -> Result<Self, i32> {
        let mut counts = [0u16; 17];
        let mut total = 0usize;
        let mut left = 1i32;
        for i in 1..=16 {
            let c = counts_in[i - 1];
            counts[i] = u16::from(c);
            total += usize::from(c);
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(WINCODEC_ERR_BADHEADER);
            }
        }
        if total != symbols.len() || total > 256 {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, bits: &mut JpegBitReader<'_>) -> Result<u8, i32> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=16 {
            code |= bits.read_bit()? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or(WINCODEC_ERR_BADIMAGE);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(WINCODEC_ERR_BADIMAGE)
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
    hit_marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
            hit_marker: None,
        }
    }

    fn next_entropy_byte(&mut self) -> Result<u8, i32> {
        if self.hit_marker.is_some() || self.pos >= self.data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b != 0xFF {
            return Ok(b);
        }
        if self.pos >= self.data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let next = self.data[self.pos];
        if next == 0x00 {
            self.pos += 1;
            return Ok(0xFF);
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let marker = self.data[self.pos];
        self.pos += 1;
        self.hit_marker = Some(marker);
        Err(WINCODEC_ERR_BADIMAGE)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, i32> {
        if self.bit_cnt == 0 {
            let byte = self.next_entropy_byte()?;
            self.bit_buf = u32::from(byte);
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok((self.bit_buf >> self.bit_cnt) & 1)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, i32> {
        let mut val = 0u32;
        let mut rem = n;
        while rem > 0 {
            if self.bit_cnt == 0 {
                let byte = self.next_entropy_byte()?;
                self.bit_buf = u32::from(byte);
                self.bit_cnt = 8;
            }
            let take = rem.min(self.bit_cnt);
            let shift = self.bit_cnt - take;
            let bits = (self.bit_buf >> shift) & ((1u32 << take) - 1);
            val = (val << take) | bits;
            self.bit_cnt -= take;
            rem -= take;
        }
        Ok(val)
    }

    #[inline]
    fn receive_extend(&mut self, nbits: u8) -> Result<i32, i32> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 15 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let v = self.read_bits(nbits)? as i32;
        let vt = 1i32 << (nbits - 1);
        if v < vt {
            Ok(v + ((-1i32 << nbits) + 1))
        } else {
            Ok(v)
        }
    }

    fn consume_restart_marker(&mut self, expected_rst: u8) -> Result<(), i32> {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        let marker = if let Some(m) = self.hit_marker.take() {
            m
        } else {
            if self.pos >= self.data.len() || self.data[self.pos] != 0xFF {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            let m = self.data[self.pos];
            self.pos += 1;
            m
        };
        if marker != 0xD0 + (expected_rst & 7) {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        Ok(())
    }
}

/// Precomputed separable 1D IDCT basis: `table[u][x] = 0.5 * C(u) * cos((2*x + 1) * u * pi / 16)`.
fn idct_basis() -> &'static [[f64; 8]; 8] {
    static BASIS: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let mut table = [[0.0f64; 8]; 8];
        for (u, row) in table.iter_mut().enumerate() {
            let cu = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
            for (x, slot) in row.iter_mut().enumerate() {
                let angle = ((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0;
                *slot = 0.5 * cu * angle.cos();
            }
        }
        table
    })
}

#[inline]
fn idct_8x8(coeffs: &[i32; 64], has_ac: bool) -> [u8; 64] {
    if !has_ac {
        let val = ((coeffs[0] as f64) * 0.125 + 128.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        return [val; 64];
    }

    let basis = idct_basis();
    let mut temp = [0.0f64; 64];
    for v in 0..8 {
        let row_off = v * 8;
        for x in 0..8 {
            let mut sum = 0.0f64;
            for u in 0..8 {
                sum += (coeffs[row_off + u] as f64) * basis[u][x];
            }
            temp[row_off + x] = sum;
        }
    }

    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f64;
            for v in 0..8 {
                sum += temp[v * 8 + x] * basis[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[inline]
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let y_f = i32::from(y) << 16;
    let cb_d = i32::from(cb) - 128;
    let cr_d = i32::from(cr) - 128;
    let r = (y_f + 91_881 * cr_d + 32_768) >> 16;
    let g = (y_f - 22_554 * cb_d - 46_802 * cr_d + 32_768) >> 16;
    let b = (y_f + 116_130 * cb_d + 32_768) >> 16;
    [
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    ]
}

fn parse_dqt(payload: &[u8], quant_tables: &mut [Option<[u16; 64]>; 4]) -> Result<(), i32> {
    let mut off = 0usize;
    while off < payload.len() {
        let pq_tq = payload[off];
        off += 1;
        let pq = pq_tq >> 4;
        let tq = usize::from(pq_tq & 0x0F);
        if pq > 1 || tq >= 4 {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let mut table = [0u16; 64];
        if pq == 0 {
            if off + 64 > payload.len() {
                return Err(WINCODEC_ERR_BADHEADER);
            }
            for (dst, &src) in table.iter_mut().zip(&payload[off..off + 64]) {
                *dst = u16::from(src);
            }
            off += 64;
        } else {
            if off + 128 > payload.len() {
                return Err(WINCODEC_ERR_BADHEADER);
            }
            for (i, dst) in table.iter_mut().enumerate() {
                let p = off + i * 2;
                *dst = u16::from_be_bytes([payload[p], payload[p + 1]]);
            }
            off += 128;
        }
        quant_tables[tq] = Some(table);
    }
    Ok(())
}

fn parse_dht(
    payload: &[u8],
    dc_tables: &mut [Option<JpegHuffman>; 4],
    ac_tables: &mut [Option<JpegHuffman>; 4],
) -> Result<(), i32> {
    let mut off = 0usize;
    while off < payload.len() {
        let tc_th = payload[off];
        off += 1;
        let tc = tc_th >> 4;
        let th = usize::from(tc_th & 0x0F);
        if tc > 1 || th >= 4 || off + 16 > payload.len() {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let mut counts = [0u8; 16];
        counts.copy_from_slice(&payload[off..off + 16]);
        off += 16;
        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if total > 256 || off + total > payload.len() {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let symbols = payload[off..off + total].to_vec();
        off += total;
        let table = JpegHuffman::build(&counts, symbols)?;
        if tc == 0 {
            dc_tables[th] = Some(table);
        } else {
            ac_tables[th] = Some(table);
        }
    }
    Ok(())
}

struct ScanSpec<'a> {
    width: u32,
    height: u32,
    components: &'a [JpegComponent],
    scan_comp_order: &'a [usize],
    dc_sel: &'a [usize],
    ac_sel: &'a [usize],
    quant_tables: &'a [Option<[u16; 64]>; 4],
    dc_tables: &'a [Option<JpegHuffman>; 4],
    ac_tables: &'a [Option<JpegHuffman>; 4],
    restart_interval: u16,
}

fn decode_scan(entropy: &[u8], spec: &ScanSpec<'_>) -> Result<(usize, Vec<u8>), i32> {
    let num_comp = spec.components.len();
    let max_h = spec
        .components
        .iter()
        .map(|c| usize::from(c.h_samp))
        .max()
        .unwrap_or(1);
    let max_v = spec
        .components
        .iter()
        .map(|c| usize::from(c.v_samp))
        .max()
        .unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcus_x = (spec.width as usize).div_ceil(mcu_w);
    let mcus_y = (spec.height as usize).div_ceil(mcu_h);
    let total_mcus = mcus_x.checked_mul(mcus_y).ok_or(WINCODEC_ERR_BADIMAGE)?;

    let out_bpp = if num_comp == 1 { 1usize } else { 3usize };
    let out_len = (spec.width as usize) * (spec.height as usize) * out_bpp;
    let mut pixels = vec![0u8; out_len];

    let mut reader = JpegBitReader::new(entropy);
    let mut dc_pred = [0i32; 3];
    let mut rst_idx = 0u8;
    let rst_interval = usize::from(spec.restart_interval);

    // Scratch space for up to 10 blocks per MCU (ITU-T T.81 B.2.2) across up to 3 components.
    // Max h_samp * v_samp per component <= 10, so store decoded 8x8 blocks per component.
    let mut comp_blocks: [Vec<[u8; 64]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ci, comp) in spec.components.iter().enumerate() {
        comp_blocks[ci].resize(
            usize::from(comp.h_samp) * usize::from(comp.v_samp),
            [0u8; 64],
        );
    }

    for mcu_idx in 0..total_mcus {
        if rst_interval > 0 && mcu_idx > 0 && (mcu_idx % rst_interval) == 0 {
            reader.consume_restart_marker(rst_idx)?;
            rst_idx = rst_idx.wrapping_add(1);
            dc_pred = [0i32; 3];
        }

        for (scan_pos, &comp_idx) in spec.scan_comp_order.iter().enumerate() {
            let comp = spec.components[comp_idx];
            let qtable = spec.quant_tables[usize::from(comp.quant_id)]
                .as_ref()
                .ok_or(WINCODEC_ERR_BADHEADER)?;
            let dc_tbl = spec.dc_tables[spec.dc_sel[scan_pos]]
                .as_ref()
                .ok_or(WINCODEC_ERR_BADHEADER)?;
            let ac_tbl = spec.ac_tables[spec.ac_sel[scan_pos]]
                .as_ref()
                .ok_or(WINCODEC_ERR_BADHEADER)?;

            let block_count = usize::from(comp.h_samp) * usize::from(comp.v_samp);
            for blk_out in comp_blocks[comp_idx].iter_mut().take(block_count) {
                let ssss = dc_tbl.decode(&mut reader)?;
                if ssss > 11 {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let diff = reader.receive_extend(ssss)?;
                dc_pred[comp_idx] = dc_pred[comp_idx].wrapping_add(diff);

                let mut coeffs = [0i32; 64];
                coeffs[0] = dc_pred[comp_idx].saturating_mul(i32::from(qtable[0]));
                let mut has_ac = false;

                let mut k = 1usize;
                while k < 64 {
                    let rs = ac_tbl.decode(&mut reader)?;
                    let r = usize::from(rs >> 4);
                    let s = rs & 0x0F;
                    if s == 0 {
                        if r == 15 {
                            if k + 16 > 64 {
                                return Err(WINCODEC_ERR_BADIMAGE);
                            }
                            k += 16;
                        } else if r == 0 {
                            break;
                        } else {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                    } else {
                        if s > 10 {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                        k += r;
                        if k >= 64 {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                        let val = reader.receive_extend(s)?;
                        if val != 0 {
                            coeffs[ZIGZAG[k]] = val.saturating_mul(i32::from(qtable[k]));
                            has_ac = true;
                        }
                        k += 1;
                    }
                }

                *blk_out = idct_8x8(&coeffs, has_ac);
            }
        }

        let mcu_x = mcu_idx % mcus_x;
        let mcu_y = mcu_idx / mcus_x;
        let base_x = mcu_x * mcu_w;
        let base_y = mcu_y * mcu_h;

        let py_limit = (spec.height as usize).saturating_sub(base_y).min(mcu_h);
        let px_limit = (spec.width as usize).saturating_sub(base_x).min(mcu_w);

        if num_comp == 1 {
            let comp = spec.components[0];
            let h0 = usize::from(comp.h_samp);
            let v0 = usize::from(comp.v_samp);
            for py in 0..py_limit {
                let sy = (py * v0) / max_v;
                let by = sy >> 3;
                let iy = sy & 7;
                let dst_row = (base_y + py) * (spec.width as usize) + base_x;
                for px in 0..px_limit {
                    let sx = (px * h0) / max_h;
                    let bx = sx >> 3;
                    let ix = sx & 7;
                    pixels[dst_row + px] = comp_blocks[0][by * h0 + bx][iy * 8 + ix];
                }
            }
        } else {
            let c0 = spec.components[0];
            let c1 = spec.components[1];
            let c2 = spec.components[2];
            let (h0, v0) = (usize::from(c0.h_samp), usize::from(c0.v_samp));
            let (h1, v1) = (usize::from(c1.h_samp), usize::from(c1.v_samp));
            let (h2, v2) = (usize::from(c2.h_samp), usize::from(c2.v_samp));

            for py in 0..py_limit {
                let sy0 = (py * v0) / max_v;
                let sy1 = (py * v1) / max_v;
                let sy2 = (py * v2) / max_v;
                let row_off = ((base_y + py) * (spec.width as usize) + base_x) * 3;
                for px in 0..px_limit {
                    let sx0 = (px * h0) / max_h;
                    let sx1 = (px * h1) / max_h;
                    let sx2 = (px * h2) / max_h;

                    let y_val =
                        comp_blocks[0][(sy0 >> 3) * h0 + (sx0 >> 3)][(sy0 & 7) * 8 + (sx0 & 7)];
                    let cb_val =
                        comp_blocks[1][(sy1 >> 3) * h1 + (sx1 >> 3)][(sy1 & 7) * 8 + (sx1 & 7)];
                    let cr_val =
                        comp_blocks[2][(sy2 >> 3) * h2 + (sx2 >> 3)][(sy2 & 7) * 8 + (sx2 & 7)];

                    let rgb = ycbcr_to_rgb(y_val, cb_val, cr_val);
                    let dst = row_off + px * 3;
                    pixels[dst..dst + 3].copy_from_slice(&rgb);
                }
            }
        }
    }

    Ok((reader.pos, pixels))
}

struct ProgGrid {
    blocks_x: usize,
    coeffs: Vec<[i32; 64]>,
}

fn find_next_marker_pos(data: &[u8], start: usize, reader: &JpegBitReader<'_>) -> usize {
    if reader.hit_marker.is_some() {
        // Rewind to the 0xFF preceding the marker byte that ended this scan.
        let mut p = reader.pos.saturating_sub(1);
        while p > 0 && data[p - 1] == 0xFF {
            p -= 1;
        }
        return start + p;
    }
    let mut p = reader.pos;
    while p < data.len() {
        if data[p] == 0xFF {
            if p + 1 < data.len() && data[p + 1] == 0x00 {
                p += 2;
                continue;
            }
            break;
        }
        p += 1;
    }
    start + p
}

#[allow(clippy::too_many_arguments)]
fn decode_progressive_scan(
    entropy: &[u8],
    width: u32,
    height: u32,
    components: &[JpegComponent],
    scan_comp_order: &[usize],
    dc_sel: &[usize],
    ac_sel: &[usize],
    dc_tables: &[Option<JpegHuffman>; 4],
    ac_tables: &[Option<JpegHuffman>; 4],
    restart_interval: u16,
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
    grids: &mut [ProgGrid],
) -> Result<usize, i32> {
    let mut reader = JpegBitReader::new(entropy);
    let mut rst_idx = 0u8;
    let rst_interval = usize::from(restart_interval);
    let is_dc = ss == 0 && se == 0;
    let mut eob_run = 0usize;

    if is_dc {
        let max_h = components
            .iter()
            .map(|c| usize::from(c.h_samp))
            .max()
            .unwrap_or(1);
        let max_v = components
            .iter()
            .map(|c| usize::from(c.v_samp))
            .max()
            .unwrap_or(1);
        let mut dc_pred = [0i32; 3];

        if scan_comp_order.len() == 1 {
            let ci = scan_comp_order[0];
            let comp = components[ci];
            let comp_w = (width as usize * usize::from(comp.h_samp)).div_ceil(max_h);
            let comp_h = (height as usize * usize::from(comp.v_samp)).div_ceil(max_v);
            let scan_bx = comp_w.div_ceil(8);
            let scan_by = comp_h.div_ceil(8);
            let bx_stride = grids[ci].blocks_x;
            let dc_tbl = if ah == 0 {
                Some(
                    dc_tables[dc_sel[0]]
                        .as_ref()
                        .ok_or(WINCODEC_ERR_BADHEADER)?,
                )
            } else {
                None
            };
            let mut dc_pred = 0i32;
            let total_blocks = scan_bx.checked_mul(scan_by).ok_or(WINCODEC_ERR_BADIMAGE)?;
            for scan_idx in 0..total_blocks {
                if rst_interval > 0 && scan_idx > 0 && (scan_idx % rst_interval) == 0 {
                    reader.consume_restart_marker(rst_idx)?;
                    rst_idx = rst_idx.wrapping_add(1);
                    dc_pred = 0;
                }
                let bx = scan_idx % scan_bx;
                let by = scan_idx / scan_bx;
                let blk_idx = by
                    .checked_mul(bx_stride)
                    .and_then(|v| v.checked_add(bx))
                    .ok_or(WINCODEC_ERR_BADIMAGE)?;
                let coeff = grids[ci]
                    .coeffs
                    .get_mut(blk_idx)
                    .ok_or(WINCODEC_ERR_BADIMAGE)?;
                if ah == 0 {
                    let ssss = dc_tbl.ok_or(WINCODEC_ERR_BADHEADER)?.decode(&mut reader)?;
                    if ssss > 11 {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let diff = reader.receive_extend(ssss)?;
                    dc_pred = dc_pred.wrapping_add(diff);
                    coeff[0] = dc_pred.wrapping_shl(u32::from(al));
                } else if reader.read_bit()? != 0 {
                    coeff[0] |= 1i32 << u32::from(al);
                }
            }
        } else {
            let mcus_x = (width as usize).div_ceil(max_h * 8);
            let mcus_y = (height as usize).div_ceil(max_v * 8);
            let total_mcus = mcus_x.checked_mul(mcus_y).ok_or(WINCODEC_ERR_BADIMAGE)?;
            for mcu_idx in 0..total_mcus {
                if rst_interval > 0 && mcu_idx > 0 && (mcu_idx % rst_interval) == 0 {
                    reader.consume_restart_marker(rst_idx)?;
                    rst_idx = rst_idx.wrapping_add(1);
                    dc_pred = [0i32; 3];
                }
                let mx = mcu_idx % mcus_x;
                let my = mcu_idx / mcus_x;
                for (scan_pos, &ci) in scan_comp_order.iter().enumerate() {
                    let comp = components[ci];
                    let hs = usize::from(comp.h_samp);
                    let vs = usize::from(comp.v_samp);
                    let dc_tbl = if ah == 0 {
                        Some(
                            dc_tables[dc_sel[scan_pos]]
                                .as_ref()
                                .ok_or(WINCODEC_ERR_BADHEADER)?,
                        )
                    } else {
                        None
                    };
                    let bx_stride = grids[ci].blocks_x;
                    for v in 0..vs {
                        let by = my * vs + v;
                        for h in 0..hs {
                            let bx = mx * hs + h;
                            let blk_idx = by
                                .checked_mul(bx_stride)
                                .and_then(|v| v.checked_add(bx))
                                .ok_or(WINCODEC_ERR_BADIMAGE)?;
                            let coeff = grids[ci]
                                .coeffs
                                .get_mut(blk_idx)
                                .ok_or(WINCODEC_ERR_BADIMAGE)?;
                            if ah == 0 {
                                let ssss =
                                    dc_tbl.ok_or(WINCODEC_ERR_BADHEADER)?.decode(&mut reader)?;
                                if ssss > 11 {
                                    return Err(WINCODEC_ERR_BADIMAGE);
                                }
                                let diff = reader.receive_extend(ssss)?;
                                dc_pred[ci] = dc_pred[ci].wrapping_add(diff);
                                coeff[0] = dc_pred[ci].wrapping_shl(u32::from(al));
                            } else if reader.read_bit()? != 0 {
                                coeff[0] |= 1i32 << u32::from(al);
                            }
                        }
                    }
                }
            }
        }
    } else {
        if scan_comp_order.len() != 1 || ss == 0 || se < ss || se >= 64 {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let max_h = components
            .iter()
            .map(|c| usize::from(c.h_samp))
            .max()
            .unwrap_or(1);
        let max_v = components
            .iter()
            .map(|c| usize::from(c.v_samp))
            .max()
            .unwrap_or(1);
        let ci = scan_comp_order[0];
        let comp = components[ci];
        let comp_w = (width as usize * usize::from(comp.h_samp)).div_ceil(max_h);
        let comp_h = (height as usize * usize::from(comp.v_samp)).div_ceil(max_v);
        let scan_bx = comp_w.div_ceil(8);
        let scan_by = comp_h.div_ceil(8);
        let bx_stride = grids[ci].blocks_x;
        let total_blocks = scan_bx.checked_mul(scan_by).ok_or(WINCODEC_ERR_BADIMAGE)?;
        let ac_tbl = ac_tables[ac_sel[0]]
            .as_ref()
            .ok_or(WINCODEC_ERR_BADHEADER)?;
        let bit_val = 1i32 << u32::from(al);

        for scan_idx in 0..total_blocks {
            if rst_interval > 0 && scan_idx > 0 && (scan_idx % rst_interval) == 0 {
                reader.consume_restart_marker(rst_idx)?;
                rst_idx = rst_idx.wrapping_add(1);
                eob_run = 0;
            }
            let bx = scan_idx % scan_bx;
            let by = scan_idx / scan_bx;
            let blk_idx = by
                .checked_mul(bx_stride)
                .and_then(|v| v.checked_add(bx))
                .ok_or(WINCODEC_ERR_BADIMAGE)?;
            let block = grids[ci]
                .coeffs
                .get_mut(blk_idx)
                .ok_or(WINCODEC_ERR_BADIMAGE)?;
            if ah == 0 {
                if eob_run > 0 {
                    eob_run -= 1;
                    continue;
                }
                let mut k = usize::from(ss);
                let end = usize::from(se);
                while k <= end {
                    let rs = ac_tbl.decode(&mut reader)?;
                    let r = usize::from(rs >> 4);
                    let s = rs & 0x0F;
                    if s == 0 {
                        if r == 15 {
                            k += 16;
                        } else {
                            eob_run = 1usize << r;
                            if r > 0 {
                                eob_run += reader.read_bits(r as u8)? as usize;
                            }
                            eob_run -= 1;
                            break;
                        }
                    } else {
                        if s > 10 {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                        k += r;
                        if k > end {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                        let val = reader.receive_extend(s)?;
                        block[ZIGZAG[k]] = val.wrapping_shl(u32::from(al));
                        k += 1;
                    }
                }
            } else {
                // ITU-T T.81 Annex G.1.2.3 AC successive approximation refinement.
                let mut k = usize::from(ss);
                let end = usize::from(se);
                if eob_run > 0 {
                    while k <= end {
                        let zz = ZIGZAG[k];
                        if block[zz] != 0 && reader.read_bit()? != 0 && (block[zz] & bit_val) == 0 {
                            let delta = if block[zz] > 0 { bit_val } else { -bit_val };
                            block[zz] = block[zz].wrapping_add(delta);
                        }
                        k += 1;
                    }
                    eob_run -= 1;
                    continue;
                }
                while k <= end {
                    let rs = ac_tbl.decode(&mut reader)?;
                    let mut r = usize::from(rs >> 4);
                    let s = rs & 0x0F;
                    let mut new_val = 0i32;
                    if s == 0 {
                        if r < 15 {
                            eob_run = 1usize << r;
                            if r > 0 {
                                eob_run += reader.read_bits(r as u8)? as usize;
                            }
                            // Force loop to refine all remaining nonzero coefficients.
                            while k <= end {
                                let zz = ZIGZAG[k];
                                if block[zz] != 0
                                    && reader.read_bit()? != 0
                                    && (block[zz] & bit_val) == 0
                                {
                                    let delta = if block[zz] > 0 { bit_val } else { -bit_val };
                                    block[zz] = block[zz].wrapping_add(delta);
                                }
                                k += 1;
                            }
                            eob_run -= 1;
                            break;
                        }
                    } else {
                        if s != 1 {
                            return Err(WINCODEC_ERR_BADIMAGE);
                        }
                        new_val = if reader.read_bit()? != 0 {
                            bit_val
                        } else {
                            -bit_val
                        };
                    }
                    while k <= end {
                        let zz = ZIGZAG[k];
                        if block[zz] != 0 {
                            if reader.read_bit()? != 0 && (block[zz] & bit_val) == 0 {
                                let delta = if block[zz] > 0 { bit_val } else { -bit_val };
                                block[zz] = block[zz].wrapping_add(delta);
                            }
                        } else {
                            if r == 0 {
                                break;
                            }
                            r -= 1;
                        }
                        k += 1;
                    }
                    if s != 0 && k <= end {
                        block[ZIGZAG[k]] = new_val;
                    }
                    k += 1;
                }
            }
        }
    }

    Ok(find_next_marker_pos(entropy, 0, &reader))
}

fn finalize_progressive_image(
    width: u32,
    height: u32,
    components: &[JpegComponent],
    quant_tables: &[Option<[u16; 64]>; 4],
    grids: &[ProgGrid],
) -> Result<(WicPixelFormat, Vec<u8>), i32> {
    let num_comp = components.len();
    let max_h = components
        .iter()
        .map(|c| usize::from(c.h_samp))
        .max()
        .unwrap_or(1);
    let max_v = components
        .iter()
        .map(|c| usize::from(c.v_samp))
        .max()
        .unwrap_or(1);

    let mut spatial: Vec<Vec<[u8; 64]>> = Vec::with_capacity(num_comp);
    for (ci, comp) in components.iter().enumerate() {
        let qt = quant_tables[usize::from(comp.quant_id)]
            .as_ref()
            .ok_or(WINCODEC_ERR_BADHEADER)?;
        let mut blks = Vec::with_capacity(grids[ci].coeffs.len());
        for raw in &grids[ci].coeffs {
            let mut deq = [0i32; 64];
            let mut has_ac = false;
            for k in 0..64 {
                let zz = ZIGZAG[k];
                let v = raw[zz].saturating_mul(i32::from(qt[k]));
                deq[zz] = v;
                if k > 0 && v != 0 {
                    has_ac = true;
                }
            }
            blks.push(idct_8x8(&deq, has_ac));
        }
        spatial.push(blks);
    }

    let w = width as usize;
    let h = height as usize;
    if num_comp == 1 {
        let bx_stride = grids[0].blocks_x;
        let mut pixels = vec![0u8; w * h];
        for y in 0..h {
            let by = y >> 3;
            let iy = y & 7;
            let row = y * w;
            for x in 0..w {
                pixels[row + x] = spatial[0][by * bx_stride + (x >> 3)][iy * 8 + (x & 7)];
            }
        }
        Ok((WicPixelFormat::Gray8, pixels))
    } else {
        let (h0, v0) = (
            usize::from(components[0].h_samp),
            usize::from(components[0].v_samp),
        );
        let (h1, v1) = (
            usize::from(components[1].h_samp),
            usize::from(components[1].v_samp),
        );
        let (h2, v2) = (
            usize::from(components[2].h_samp),
            usize::from(components[2].v_samp),
        );
        let (bx0, bx1, bx2) = (grids[0].blocks_x, grids[1].blocks_x, grids[2].blocks_x);
        let mut pixels = vec![0u8; w * h * 3];
        for y in 0..h {
            let sy0 = (y * v0) / max_v;
            let sy1 = (y * v1) / max_v;
            let sy2 = (y * v2) / max_v;
            let row = y * w * 3;
            for x in 0..w {
                let sx0 = (x * h0) / max_h;
                let sx1 = (x * h1) / max_h;
                let sx2 = (x * h2) / max_h;
                let yv = spatial[0][(sy0 >> 3) * bx0 + (sx0 >> 3)][(sy0 & 7) * 8 + (sx0 & 7)];
                let cb = spatial[1][(sy1 >> 3) * bx1 + (sx1 >> 3)][(sy1 & 7) * 8 + (sx1 & 7)];
                let cr = spatial[2][(sy2 >> 3) * bx2 + (sx2 >> 3)][(sy2 & 7) * 8 + (sx2 & 7)];
                let rgb = ycbcr_to_rgb(yv, cb, cr);
                let dst = row + x * 3;
                pixels[dst..dst + 3].copy_from_slice(&rgb);
            }
        }
        Ok((WicPixelFormat::Rgb24, pixels))
    }
}

/// Decodes baseline (`SOF0`) and progressive (`SOF2`) JPEG bytes into a [`DecodedImage`] (`Gray8` or `Rgb24`).
pub fn decode_jpeg(data: &[u8]) -> Result<DecodedImage, i32> {
    const JPEG_MAX_PROGRESSIVE_SCANS: usize = 256;
    if data.len() > crate::wic_com::WIC_MAX_INPUT_BYTES {
        return Err(crate::d3d12_com::E_OUTOFMEMORY);
    }
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let mut pos = 2usize;
    let mut quant_tables: [Option<[u16; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut restart_interval = 0u16;
    let mut frame_info: Option<(u32, u32, Vec<JpegComponent>)> = None;
    let mut is_progressive = false;
    let mut prog_grids: Vec<ProgGrid> = Vec::new();
    let mut saw_prog_scan = false;
    let mut prog_scan_count = 0usize;
    let mut decoded_pixels: Option<(u32, u32, WicPixelFormat, Vec<u8>)> = None;

    while pos < data.len() {
        if pos < data.len() && data[pos] != 0xFF {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let marker = data[pos];
        pos += 1;

        match marker {
            0x00 => return Err(WINCODEC_ERR_BADHEADER),
            0xD9 => break, // EOI
            0xD8 => return Err(WINCODEC_ERR_BADHEADER),
            0x01 | 0xD0..=0xD7 => continue, // TEM / RSTm
            _ => {}
        }

        let seg_hdr_end = pos.checked_add(2).ok_or(WINCODEC_ERR_BADIMAGE)?;
        if seg_hdr_end > data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let seg_len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        let seg_end = pos.checked_add(seg_len).ok_or(WINCODEC_ERR_BADIMAGE)?;
        if seg_len < 2 || seg_end > data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let payload = &data[seg_hdr_end..seg_end];
        pos = seg_end;

        match marker {
            0xDB => parse_dqt(payload, &mut quant_tables)?,
            0xC4 => parse_dht(payload, &mut dc_tables, &mut ac_tables)?,
            0xDD => {
                if payload.len() != 2 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                restart_interval = u16::from_be_bytes([payload[0], payload[1]]);
            }
            0xC0 | 0xC2 => {
                if frame_info.is_some() || payload.len() < 6 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                is_progressive = marker == 0xC2;
                let precision = payload[0];
                if precision != 8 {
                    return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                }
                let height = u32::from(u16::from_be_bytes([payload[1], payload[2]]));
                let width = u32::from(u16::from_be_bytes([payload[3], payload[4]]));
                let nf = payload[5];
                if !matches!(nf, 1 | 3) {
                    return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                }
                let expected_len = 6 + 3 * usize::from(nf);
                if payload.len() != expected_len {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let bpp = if nf == 1 { 1 } else { 3 };
                let _ = validate_image_dims(width, height, bpp)?;

                let mut comps = Vec::with_capacity(usize::from(nf));
                let mut total_mcu_blocks = 0usize;
                for i in 0..usize::from(nf) {
                    let base = 6 + i * 3;
                    let id = payload[base];
                    let samp = payload[base + 1];
                    let h_samp = samp >> 4;
                    let v_samp = samp & 0x0F;
                    let quant_id = payload[base + 2];
                    if h_samp == 0 || h_samp > 4 || v_samp == 0 || v_samp > 4 || quant_id >= 4 {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    if comps.iter().any(|c: &JpegComponent| c.id == id) {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    total_mcu_blocks += usize::from(h_samp) * usize::from(v_samp);
                    comps.push(JpegComponent {
                        id,
                        h_samp,
                        v_samp,
                        quant_id,
                    });
                }
                if total_mcu_blocks > 10 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if is_progressive {
                    let max_h = comps
                        .iter()
                        .map(|c| usize::from(c.h_samp))
                        .max()
                        .unwrap_or(1);
                    let max_v = comps
                        .iter()
                        .map(|c| usize::from(c.v_samp))
                        .max()
                        .unwrap_or(1);
                    let mcus_x = (width as usize).div_ceil(max_h * 8);
                    let mcus_y = (height as usize).div_ceil(max_v * 8);
                    prog_grids.clear();
                    let mut total_coeff_bytes = 0usize;
                    for comp in &comps {
                        let bx = mcus_x
                            .checked_mul(usize::from(comp.h_samp))
                            .ok_or(WINCODEC_ERR_BADIMAGE)?;
                        let by = mcus_y
                            .checked_mul(usize::from(comp.v_samp))
                            .ok_or(WINCODEC_ERR_BADIMAGE)?;
                        let n = bx.checked_mul(by).ok_or(WINCODEC_ERR_BADIMAGE)?;
                        let comp_bytes = n
                            .checked_mul(std::mem::size_of::<[i32; 64]>())
                            .ok_or(crate::d3d12_com::E_OUTOFMEMORY)?;
                        total_coeff_bytes = total_coeff_bytes
                            .checked_add(comp_bytes)
                            .ok_or(crate::d3d12_com::E_OUTOFMEMORY)?;
                        if total_coeff_bytes > crate::wic_com::WIC_MAX_DECODED_BYTES {
                            return Err(crate::d3d12_com::E_OUTOFMEMORY);
                        }
                        prog_grids.push(ProgGrid {
                            blocks_x: bx,
                            coeffs: vec![[0i32; 64]; n],
                        });
                    }
                }
                frame_info = Some((width, height, comps));
            }
            // Extended sequential, lossless, differential, arithmetic coding:
            0xC1 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCF => {
                return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
            }
            0xDA => {
                let Some((width, height, ref comps)) = frame_info else {
                    return Err(WINCODEC_ERR_BADHEADER);
                };
                if (!is_progressive && decoded_pixels.is_some()) || payload.is_empty() {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let ns = usize::from(payload[0]);
                if ns == 0 || ns > 4 || payload.len() != 1 + 2 * ns + 3 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if !is_progressive && ns != comps.len() {
                    return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                }
                let ss = payload[1 + 2 * ns];
                let se = payload[2 + 2 * ns];
                let ah_al = payload[3 + 2 * ns];
                let ah = ah_al >> 4;
                let al = ah_al & 0x0F;
                if is_progressive && (ah > 13 || al > 13) {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let is_dc_scan = ss == 0 && se == 0;
                let mut scan_comp_order = Vec::with_capacity(ns);
                let mut dc_sel = Vec::with_capacity(ns);
                let mut ac_sel = Vec::with_capacity(ns);
                for j in 0..ns {
                    let cs = payload[1 + j * 2];
                    let td_ta = payload[1 + j * 2 + 1];
                    let td = usize::from(td_ta >> 4);
                    let ta = usize::from(td_ta & 0x0F);
                    if td >= 4 || ta >= 4 {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    let comp_idx = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or(WINCODEC_ERR_BADHEADER)?;
                    if scan_comp_order.contains(&comp_idx) {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    if quant_tables[usize::from(comps[comp_idx].quant_id)].is_none() {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    if (!is_progressive || (is_dc_scan && ah == 0)) && dc_tables[td].is_none() {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    if (!is_progressive || !is_dc_scan) && ac_tables[ta].is_none() {
                        return Err(WINCODEC_ERR_BADHEADER);
                    }
                    scan_comp_order.push(comp_idx);
                    dc_sel.push(td);
                    ac_sel.push(ta);
                }

                if is_progressive {
                    prog_scan_count += 1;
                    if prog_scan_count > JPEG_MAX_PROGRESSIVE_SCANS {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let consumed = decode_progressive_scan(
                        &data[pos..],
                        width,
                        height,
                        comps,
                        &scan_comp_order,
                        &dc_sel,
                        &ac_sel,
                        &dc_tables,
                        &ac_tables,
                        restart_interval,
                        ss,
                        se,
                        ah,
                        al,
                        &mut prog_grids,
                    )?;
                    pos += consumed;
                    saw_prog_scan = true;
                } else {
                    if ss != 0 || se != 63 || ah_al != 0 {
                        return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                    }
                    let spec = ScanSpec {
                        width,
                        height,
                        components: comps,
                        scan_comp_order: &scan_comp_order,
                        dc_sel: &dc_sel,
                        ac_sel: &ac_sel,
                        quant_tables: &quant_tables,
                        dc_tables: &dc_tables,
                        ac_tables: &ac_tables,
                        restart_interval,
                    };
                    let (consumed, pixels) = decode_scan(&data[pos..], &spec)?;
                    pos += consumed;
                    let format = if comps.len() == 1 {
                        WicPixelFormat::Gray8
                    } else {
                        WicPixelFormat::Rgb24
                    };
                    decoded_pixels = Some((width, height, format, pixels));
                }
            }
            // APPn / COM / DNL / DHP / EXP: safely skip.
            _ => {}
        }
    }

    if is_progressive && saw_prog_scan {
        if let Some((width, height, ref comps)) = frame_info {
            let (format, pixels) =
                finalize_progressive_image(width, height, comps, &quant_tables, &prog_grids)?;
            decoded_pixels = Some((width, height, format, pixels));
        }
    }

    let Some((width, height, format, pixels)) = decoded_pixels else {
        return Err(WINCODEC_ERR_BADIMAGE);
    };

    Ok(DecodedImage {
        width,
        height,
        format,
        container: GUID_CONTAINER_FORMAT_JPEG,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const JPEG_444_8X8: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02,
        0x02, 0x05, 0x04, 0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08, 0x09, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A, 0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A,
        0x07, 0x06, 0x07, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08,
        0x00, 0x08, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xC4, 0x00, 0x1F, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x11, 0x00, 0x02, 0x01, 0x02,
        0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00, 0x01, 0x02,
        0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
        0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47,
        0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
        0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84,
        0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
        0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
        0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
        0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01,
        0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0x87, 0xF6, 0x83, 0xFF, 0x00, 0x82, 0x60,
        0x7F, 0xC8, 0xBD, 0xFF, 0x00, 0x17, 0xC3, 0xFE, 0x7E, 0x7F, 0xE6, 0x5A, 0xFF, 0x00, 0xAE,
        0x3F, 0xF4, 0xF3, 0x5F, 0x07, 0xF4, 0x73, 0xF1, 0x67, 0xE3, 0xFF, 0x00, 0x63, 0xFE, 0x4F,
        0xF9, 0x79, 0xFE, 0x2F, 0xFA, 0x76, 0x79, 0x9F, 0x4A, 0x0F, 0x1C, 0xBF, 0xE4, 0x57, 0xFF,
        0x00, 0x09, 0xFF, 0x00, 0xF3, 0xFF, 0x00, 0xFE, 0x5E, 0xFF, 0x00, 0xD7, 0x9F, 0xFA, 0x74,
        0x7F, 0xFF, 0xD9,
    ];

    const JPEG_420_16X16: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02,
        0x02, 0x05, 0x04, 0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08, 0x09, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A, 0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A,
        0x07, 0x06, 0x07, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x10,
        0x00, 0x10, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xC4, 0x00, 0x1F, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x11, 0x00, 0x02, 0x01, 0x02,
        0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00, 0x01, 0x02,
        0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
        0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47,
        0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
        0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84,
        0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
        0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
        0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
        0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01,
        0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0xF3, 0x3A, 0xF8, 0x6E, 0xBF, 0xA4, 0x4A,
        0xF8, 0x6E, 0xB9, 0x78, 0x17, 0xC5, 0x9F, 0xF7, 0x8F, 0xF6, 0x3F, 0xE4, 0xFF, 0x00, 0x97,
        0x9F, 0xE2, 0xFF, 0x00, 0xA7, 0x65, 0x7D, 0x2B, 0x3C, 0x70, 0xFF, 0x00, 0x91, 0x3F, 0xFC,
        0x27, 0xFF, 0x00, 0xD0, 0x47, 0xFC, 0xBD, 0xFF, 0x00, 0xAF, 0x1F, 0xF4, 0xEC, 0xFF, 0xD9,
    ];

    const JPEG_422_16X8: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02,
        0x02, 0x05, 0x04, 0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08, 0x09, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A, 0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A,
        0x07, 0x06, 0x07, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08,
        0x00, 0x10, 0x03, 0x01, 0x21, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xC4, 0x00, 0x1F, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x11, 0x00, 0x02, 0x01, 0x02,
        0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00, 0x01, 0x02,
        0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
        0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47,
        0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
        0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84,
        0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
        0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
        0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
        0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01,
        0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0xE3, 0xFE, 0x19, 0xFE, 0xDA, 0xDF, 0xEA,
        0xFF, 0x00, 0xE2, 0x6F, 0xE9, 0xFC, 0x75, 0xF4, 0x37, 0xC3, 0x3F, 0xDB, 0x5B, 0xFD, 0x5F,
        0xFC, 0x4D, 0xBD, 0x3F, 0xE5, 0xA5, 0x7E, 0x3D, 0xC5, 0x7C, 0x07, 0xF1, 0x7B, 0x86, 0xFF,
        0x00, 0x47, 0xFF, 0x00, 0x0C, 0xFF, 0x00, 0x83, 0xEE, 0x76, 0xFD, 0x0F, 0xFF, 0xD9,
    ];

    const JPEG_GRAY_8X8: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02,
        0x02, 0x05, 0x04, 0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
        0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08, 0x09, 0x0A, 0x0A,
        0x0A, 0x0A, 0x0A, 0x06, 0x08, 0x0B, 0x0C, 0x0B, 0x0A, 0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF,
        0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xF3, 0xFF,
        0x00, 0xF8, 0x26, 0xDF, 0xFC, 0x13, 0x6F, 0xFE, 0x3C, 0x3F, 0xE2, 0x41, 0xFD, 0xDF, 0xF9,
        0x65, 0x5F, 0xFF, 0xD9,
    ];

    const JPEG_PROG_8X8: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x03, 0x02, 0x02, 0x03, 0x02,
        0x02, 0x03, 0x03, 0x03, 0x03, 0x04, 0x03, 0x03, 0x04, 0x05, 0x08, 0x05, 0x05, 0x04, 0x04,
        0x05, 0x0A, 0x07, 0x07, 0x06, 0x08, 0x0C, 0x0A, 0x0C, 0x0C, 0x0B, 0x0A, 0x0B, 0x0B, 0x0D,
        0x0E, 0x12, 0x10, 0x0D, 0x0E, 0x11, 0x0E, 0x0B, 0x0B, 0x10, 0x16, 0x10, 0x11, 0x13, 0x14,
        0x15, 0x15, 0x15, 0x0C, 0x0F, 0x17, 0x18, 0x16, 0x14, 0x18, 0x12, 0x14, 0x15, 0x14, 0xFF,
        0xDB, 0x00, 0x43, 0x01, 0x03, 0x04, 0x04, 0x05, 0x04, 0x05, 0x09, 0x05, 0x05, 0x09, 0x14,
        0x0D, 0x0B, 0x0D, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
        0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
        0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
        0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0xFF, 0xC2, 0x00, 0x11, 0x08, 0x00, 0x08,
        0x00, 0x08, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
        0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xC4, 0x00, 0x15, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x06, 0xFF, 0xDA,
        0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x10, 0x03, 0x10, 0x00, 0x00, 0x01, 0x90, 0x70, 0xBF,
        0xFF, 0xD9,
    ];

    fn assert_rgb_close(actual: &[u8], expected: [u8; 3], tol: i32) {
        for i in 0..3 {
            assert!(
                (i32::from(actual[i]) - i32::from(expected[i])).abs() <= tol,
                "channel {i}: actual={} expected={}",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    fn jpeg_444_420_422_and_grayscale_decode() {
        // 1. 8x8 4:4:4 RGB
        let img444 = decode_jpeg(JPEG_444_8X8).expect("decode 4:4:4 JPEG");
        assert_eq!((img444.width, img444.height), (8, 8));
        assert_eq!(img444.format, WicPixelFormat::Rgb24);
        assert_rgb_close(&img444.pixels[0..3], [200, 60, 30], 18);
        assert_rgb_close(&img444.pixels[(7 * 8 + 7) * 3..][..3], [40, 210, 170], 18);

        // 2. 16x16 4:2:0 RGB
        let img420 = decode_jpeg(JPEG_420_16X16).expect("decode 4:2:0 JPEG");
        assert_eq!((img420.width, img420.height), (16, 16));
        assert_eq!(img420.format, WicPixelFormat::Rgb24);
        assert_rgb_close(&img420.pixels[0..3], [220, 50, 120], 18);
        assert_rgb_close(
            &img420.pixels[(15 * 16 + 15) * 3..][..3],
            [30, 200, 120],
            18,
        );

        // 3. 16x8 4:2:2 RGB
        let img422 = decode_jpeg(JPEG_422_16X8).expect("decode 4:2:2 JPEG");
        assert_eq!((img422.width, img422.height), (16, 8));
        assert_eq!(img422.format, WicPixelFormat::Rgb24);
        assert_rgb_close(&img422.pixels[0..3], [30, 210, 90], 18);
        assert_rgb_close(&img422.pixels[(7 * 16 + 15) * 3..][..3], [240, 70, 90], 18);

        // 4. 8x8 Grayscale
        let imgg = decode_jpeg(JPEG_GRAY_8X8).expect("decode grayscale JPEG");
        assert_eq!((imgg.width, imgg.height), (8, 8));
        assert_eq!(imgg.format, WicPixelFormat::Gray8);
        assert!(imgg.pixels[0] <= 12);
        assert!((i32::from(imgg.pixels[63]) - 224).abs() <= 12);
    }

    #[test]
    fn jpeg_restart_markers_16bit_dqt_com_and_byte_stuffing() {
        // Construct a 16x8 grayscale SOF0 JPEG with:
        // - COM marker ("AL-TEST")
        // - 16-bit DQT (pq=1) with DC quant = 16
        // - DRI = 1 (restart after every 8x8 MCU)
        // - DC Huffman: code 0 (1 bit) -> cat 0; code 10 (2 bits) -> cat 8 (value +128..+255 or -255..-128)
        //   Wait: cat 0 -> 0 (delta=0), cat 4 -> 4-bit diff! Let's encode DC=120 (0x78 -> +120? Wait: 120*16 = 1920?
        //   Even simpler: quant[0] = 1 (16-bit BE: 0x00, 0x01) -> DC=64 -> 64*1 = 64 -> 64*0.125+128 = 136!
        //   And to force 0xFF 0x00 byte stuffing, pick Huffman codes that produce a 0xFF byte!
        //   Suppose DC cat 0 = code `0` (len 1), cat 7 = code `1111110` (len 7), AC EOB = code `1` (len 1)?
        //   Let's use DC: cat 7 -> code 0 (1 bit), wait: 1 code of len 1 leaves room for 1 code of len 1:
        //   Actually 1-bit code `1` = cat 7, then 7 bits of `1111111` (diff = +127): that makes 8 consecutive 1-bits = 0xFF!
        //   Then AC EOB = code `0` (len 1)!
        //   So MCU 0 bits: `1` (cat 7) + `1111111` (+127) + `0` (EOB) = 9 bits: `1111_1111` (`0xFF`, stuffed `0xFF 0x00`!) + `0_1111111` (padded).
        //   Then RST0 (`0xFF 0xD0`), resetting DC predictor to 0!
        //   Then MCU 1 bits: `0` (cat 0? Let's make len 2 codes: `00`=cat0, `11`=cat7, `01`=cat1):
        //   Actually simpler: DC table has `0` = cat 0 (len 1), `1` = cat 7 (len 1). Wait: MCU 1 wants DC = -127 (`0000000` in 7-bit) -> `1` + `0000000` + `0` (EOB) = `1000_0000` (`0x80`), `0_0000000`!
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI
                                               // COM marker
        jpeg.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x09]);
        jpeg.extend_from_slice(b"AL-TEST");
        // 16-bit DQT (pq=1, tq=0): 128 bytes of 0x00, 0x01
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x83, 0x10]);
        for _ in 0..64 {
            jpeg.extend_from_slice(&1u16.to_be_bytes());
        }
        // DRI = 1
        jpeg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01]);
        // SOF0: 16x8, 1 component
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC0: 2 codes of len 1 (`0` -> cat 0, `1` -> cat 7)
        jpeg.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x15, 0x00, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7,
        ]);
        // DHT AC0: 1 code of len 1 (`0` -> EOB 0x00)
        jpeg.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        // SOS
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        // Entropy MCU 0: `11111111` (0xFF stuffed -> 0xFF 0x00) + `0_1111111` (0x7F)
        jpeg.extend_from_slice(&[0xFF, 0x00, 0x7F]);
        // RST0
        jpeg.extend_from_slice(&[0xFF, 0xD0]);
        // Entropy MCU 1: `1` (cat 7) + `0000000` (-127) + `0` (EOB) = `10000000` (0x80), `00000000` (0x00)
        jpeg.extend_from_slice(&[0x80, 0x00]);
        // EOI
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let img = decode_jpeg(&jpeg).expect("decode DRI + 16-bit DQT + byte-stuffed JPEG");
        assert_eq!((img.width, img.height), (16, 8));
        assert_eq!(img.format, WicPixelFormat::Gray8);
        // MCU 0: 127 * 0.125 + 128 = 143.875 -> 144
        assert_eq!(img.pixels[0], 144);
        // MCU 1 (DC reset by RST0): -127 * 0.125 + 128 = 112.125 -> 112
        assert_eq!(img.pixels[8], 112);
    }

    #[test]
    fn jpeg_decodes_progressive_sof2() {
        let img = decode_jpeg(JPEG_PROG_8X8).expect("progressive SOF2 JPEG must decode");
        assert_eq!(img.width, 8);
        assert_eq!(img.height, 8);
        assert_eq!(img.format, WicPixelFormat::Rgb24);
        assert_eq!(img.pixels.len(), 8 * 8 * 3);
    }

    #[test]
    fn jpeg_decodes_progressive_sof2_non_multiple_of_16_420() {
        // 24x20 4:2:0 progressive SOF2 (luma scan is 3x3 blocks, not MCU-padded 4x4).
        const JPEG_PROG_24X20_420: &[u8] = &[
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00,
            0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x03, 0x02, 0x02,
            0x03, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x04, 0x03, 0x03, 0x04, 0x05, 0x08, 0x05,
            0x05, 0x04, 0x04, 0x05, 0x0a, 0x07, 0x07, 0x06, 0x08, 0x0c, 0x0a, 0x0c, 0x0c, 0x0b,
            0x0a, 0x0b, 0x0b, 0x0d, 0x0e, 0x12, 0x10, 0x0d, 0x0e, 0x11, 0x0e, 0x0b, 0x0b, 0x10,
            0x16, 0x10, 0x11, 0x13, 0x14, 0x15, 0x15, 0x15, 0x0c, 0x0f, 0x17, 0x18, 0x16, 0x14,
            0x18, 0x12, 0x14, 0x15, 0x14, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x03, 0x04, 0x04, 0x05,
            0x04, 0x05, 0x09, 0x05, 0x05, 0x09, 0x14, 0x0d, 0x0b, 0x0d, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0xff, 0xc2, 0x00, 0x11, 0x08, 0x00, 0x14, 0x00, 0x18, 0x03,
            0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x18, 0x00,
            0x01, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x04, 0x05, 0x06, 0x07, 0xff, 0xc4, 0x00, 0x17, 0x01, 0x00, 0x03,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x03, 0x06, 0x07, 0x04, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x10, 0x03,
            0x10, 0x00, 0x00, 0x01, 0xa1, 0x81, 0x16, 0xe8, 0x6c, 0x99, 0x67, 0x40, 0x33, 0x47,
            0x39, 0xfe, 0xac, 0xdc, 0x6d, 0x58, 0x94, 0xac, 0xff, 0x00, 0xff, 0xc4, 0x00, 0x1c,
            0x10, 0x00, 0x01, 0x04, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x02, 0x04, 0x05, 0x10, 0x01, 0x14, 0x15, 0x33, 0xff, 0xda,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x05, 0x02, 0x1e, 0x79, 0x1b, 0x8b, 0x23, 0x92,
            0x97, 0xd8, 0xe5, 0xb6, 0xa8, 0x2a, 0xff, 0xc4, 0x00, 0x1f, 0x11, 0x00, 0x00, 0x05,
            0x04, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x11, 0x51, 0x10, 0x15, 0x33, 0xff, 0xda, 0x00,
            0x08, 0x01, 0x03, 0x01, 0x01, 0x3f, 0x01, 0xac, 0x5c, 0xf4, 0xf7, 0x60, 0x3a, 0x84,
            0x67, 0x26, 0x5a, 0x1d, 0x83, 0x5a, 0x31, 0x33, 0xc1, 0x5c, 0x7f, 0xff, 0xc4, 0x00,
            0x24, 0x11, 0x00, 0x00, 0x04, 0x02, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x04, 0x05, 0x00, 0x01, 0x10, 0x11, 0x16, 0x22,
            0x31, 0x35, 0x52, 0x81, 0xa1, 0xb1, 0xd1, 0xff, 0xda, 0x00, 0x08, 0x01, 0x02, 0x01,
            0x01, 0x3f, 0x01, 0x25, 0xad, 0x4b, 0x59, 0x81, 0x58, 0x7c, 0xae, 0x87, 0x1a, 0xa2,
            0xd2, 0x24, 0xd2, 0x2e, 0x3d, 0x87, 0xbc, 0xbc, 0xcd, 0xbb, 0x95, 0x1f, 0xff, 0xc4,
            0x00, 0x20, 0x10, 0x00, 0x01, 0x03, 0x02, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x03, 0x10, 0x02, 0x11, 0x12, 0x31, 0x33,
            0x71, 0x81, 0xa2, 0xc1, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x06, 0x3f, 0x02,
            0x43, 0x78, 0xca, 0x94, 0xe0, 0x76, 0x90, 0x70, 0xda, 0xcb, 0x4f, 0xb1, 0x87, 0xb8,
            0xf6, 0x3f, 0xff, 0xc4, 0x00, 0x1d, 0x10, 0x01, 0x00, 0x01, 0x03, 0x05, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x10, 0x61, 0xf0,
            0x11, 0x20, 0x51, 0xd1, 0xf1, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3f,
            0x21, 0x99, 0x36, 0x69, 0xe4, 0x30, 0x75, 0xa9, 0x68, 0x53, 0x9b, 0xcc, 0xfd, 0x9b,
            0x1b, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00,
            0x10, 0xff, 0x00, 0xef, 0xc3, 0xff, 0xc4, 0x00, 0x1d, 0x11, 0x01, 0x00, 0x01, 0x03,
            0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x10, 0x11, 0xb1, 0x21, 0x31, 0x41, 0xd1, 0xf1, 0xff, 0xda, 0x00, 0x08, 0x01, 0x03,
            0x01, 0x01, 0x3f, 0x10, 0x62, 0x9d, 0x80, 0x68, 0xdd, 0x0e, 0x52, 0x78, 0x07, 0x73,
            0x03, 0x25, 0x3f, 0xff, 0xc4, 0x00, 0x1a, 0x11, 0x01, 0x00, 0x02, 0x03, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x11, 0x21, 0x00,
            0x10, 0x41, 0xf1, 0xff, 0xda, 0x00, 0x08, 0x01, 0x02, 0x01, 0x01, 0x3f, 0x10, 0x02,
            0x53, 0x8c, 0x82, 0xdb, 0x14, 0x57, 0x53, 0xb9, 0xe1, 0x6d, 0xbb, 0xff, 0xc4, 0x00,
            0x1e, 0x10, 0x00, 0x01, 0x01, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x10, 0x11, 0x20, 0x21, 0x31, 0x61, 0xa1, 0xc1,
            0xf0, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3f, 0x10, 0x58, 0x26, 0x1c,
            0xc6, 0xd0, 0x79, 0x9a, 0x3a, 0xc9, 0x9e, 0x96, 0x42, 0xd3, 0x7f, 0xff, 0xd9,
        ];
        let img = decode_jpeg(JPEG_PROG_24X20_420)
            .expect("24x20 4:2:0 progressive SOF2 JPEG must decode");
        assert_eq!((img.width, img.height), (24, 20));
        assert_eq!(img.format, WicPixelFormat::Rgb24);
        // Top-left corner (red ~(220, 60, 40)), top-right (blue ~(30, 80, 180)), bottom-right (green ~(40, 200, 90))
        let px = |x: usize, y: usize| -> [u8; 3] {
            let i = (y * 24 + x) * 3;
            [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]]
        };
        let tl = px(2, 2);
        let tr = px(20, 2);
        let br = px(20, 16);
        assert!(tl[0] > 180 && tl[1] < 95 && tl[2] < 80, "tl={tl:?}");
        assert!(tr[2] > 140 && tr[0] < 70, "tr={tr:?}");
        assert!(br[1] > 155 && br[0] < 85 && br[2] < 130, "br={br:?}");
    }

    #[test]
    fn jpeg_rejects_unsupported_and_malformed_safely() {
        // Arithmetic coding SOF9
        let mut arith = JPEG_GRAY_8X8.to_vec();
        let sof_pos = arith.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        arith[sof_pos + 1] = 0xC9;
        assert_eq!(
            decode_jpeg(&arith),
            Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT)
        );

        // CMYK (4 components)
        let cmyk = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x14, 0x08, 0x00, 0x08, 0x00, 0x08, 0x04, 1, 0x11, 0, 2,
            0x11, 0, 3, 0x11, 0, 4, 0x11, 0, 0xFF, 0xD9,
        ];
        assert_eq!(decode_jpeg(&cmyk), Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT));

        // Dimension bomb
        let bomb = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x60, 0x00, 0x60, 0x00, 0x01, 0x01, 0x11,
            0x00, 0xFF, 0xD9,
        ];
        assert_eq!(decode_jpeg(&bomb), Err(WINCODEC_ERR_BADIMAGE));

        // Every truncated prefix must fail cleanly without panicking.
        for cut in 0..JPEG_444_8X8.len() - 2 {
            assert!(decode_jpeg(&JPEG_444_8X8[..cut]).is_err());
        }
    }
}
