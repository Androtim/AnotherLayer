use super::*;

// ---- Bitcode Bitstream Reader ----

#[derive(Debug, Clone)]
pub(super) enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Debug, Clone)]
pub(super) struct AbbrevDef {
    ops: Vec<AbbrevOp>,
}

#[derive(Debug, Clone)]
pub(super) struct BitcodeRecord {
    pub(super) code: u32,
    pub(super) ops: Vec<u64>,
    pub(super) blob: Vec<u8>,
}

pub(super) struct BitstreamReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitstreamReader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, AlError> {
        if data.len() > MAX_BITCODE_BYTES {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL bitcode exceeds {} byte safety cap", MAX_BITCODE_BYTES),
            ));
        }
        if data.len() < 4 || (data.len() % 4) != 0 {
            return Err(AlError::parse(
                "shader::dxil",
                format!(
                    "DXIL bitcode byte length {} must be >= 4 and dword-aligned",
                    data.len()
                ),
            ));
        }
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic != DXIL_LLVM_BITCODE_MAGIC {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid LLVM bitcode magic 0x{magic:08x}"),
            ));
        }
        Ok(Self {
            data,
            bit_pos: 32,
            total_bits: data.len() * 8,
        })
    }

    fn read_bits(&mut self, n: u32, end_bits: usize) -> Result<u64, AlError> {
        if n > 64 {
            return Err(AlError::parse("shader::dxil", "bit read width > 64"));
        }
        let next = self
            .bit_pos
            .checked_add(n as usize)
            .ok_or_else(|| AlError::parse("shader::dxil", "bitstream offset overflow"))?;
        if next > end_bits || next > self.total_bits {
            return Err(AlError::parse(
                "shader::dxil",
                "unexpected end of DXIL bitcode stream",
            ));
        }
        let mut out = 0u64;
        for i in 0..n {
            let bp = self.bit_pos + i as usize;
            let byte = self.data[bp >> 3];
            let bit = u64::from((byte >> (bp & 7)) & 1);
            out |= bit << i;
        }
        self.bit_pos = next;
        Ok(out)
    }

    fn read_vbr_u128(&mut self, width: u32, end_bits: usize) -> Result<u128, AlError> {
        if !(2..=32).contains(&width) {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid VBR width {width}"),
            ));
        }
        let payload_bits = width - 1;
        let payload_mask = (1u64 << payload_bits) - 1;
        let cont_bit = 1u64 << payload_bits;
        let mut acc = 0u128;
        let mut shift = 0u32;
        for _ in 0..16 {
            let chunk = self.read_bits(width, end_bits)?;
            let low = u128::from(chunk & payload_mask);
            if shift >= 128 {
                return Err(AlError::parse("shader::dxil", "VBR integer overflow"));
            }
            acc |= low << shift;
            if (chunk & cont_bit) == 0 {
                return Ok(acc);
            }
            shift += payload_bits;
        }
        Err(AlError::parse(
            "shader::dxil",
            "unterminated VBR integer in DXIL bitstream",
        ))
    }

    fn read_vbr(&mut self, width: u32, end_bits: usize) -> Result<u64, AlError> {
        Ok(self.read_vbr_u128(width, end_bits)? as u64)
    }

    fn align_32(&mut self, end_bits: usize) -> Result<(), AlError> {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            let pad = 32 - rem;
            let next = self
                .bit_pos
                .checked_add(pad)
                .ok_or_else(|| AlError::parse("shader::dxil", "align32 overflow"))?;
            if next > end_bits || next > self.total_bits {
                return Err(AlError::parse(
                    "shader::dxil",
                    "DXIL bitstream truncated during align32",
                ));
            }
            self.bit_pos = next;
        }
        Ok(())
    }

    fn read_char6(&mut self, end_bits: usize) -> Result<u8, AlError> {
        let v = self.read_bits(6, end_bits)? as u8;
        Ok(match v {
            0..=25 => b'a' + v,
            26..=51 => b'A' + (v - 26),
            52..=61 => b'0' + (v - 52),
            62 => b'.',
            _ => b'_',
        })
    }

    fn read_abbrev_scalar(&mut self, op: &AbbrevOp, end_bits: usize) -> Result<u64, AlError> {
        match op {
            AbbrevOp::Literal(v) => Ok(*v),
            AbbrevOp::Fixed(w) => self.read_bits(*w, end_bits),
            AbbrevOp::Vbr(w) => self.read_vbr(*w, end_bits),
            AbbrevOp::Char6 => Ok(u64::from(self.read_char6(end_bits)?)),
            AbbrevOp::Array(_) | AbbrevOp::Blob => Err(AlError::parse(
                "shader::dxil",
                "nested Array/Blob encoding inside scalar abbreviation operand",
            )),
        }
    }

    fn read_single_abbrev_op(&mut self, end_bits: usize) -> Result<AbbrevOp, AlError> {
        let is_literal = self.read_bits(1, end_bits)?;
        if is_literal != 0 {
            let lit = self.read_vbr(8, end_bits)?;
            return Ok(AbbrevOp::Literal(lit));
        }
        let enc = self.read_bits(3, end_bits)?;
        match enc {
            1 => {
                let w = self.read_vbr(5, end_bits)? as u32;
                if w > 64 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("Fixed abbrev width {w} > 64"),
                    ));
                }
                Ok(AbbrevOp::Fixed(w))
            }
            2 => {
                let w = self.read_vbr(5, end_bits)? as u32;
                if !(2..=32).contains(&w) {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("VBR abbrev width {w} out of range 2..=32"),
                    ));
                }
                Ok(AbbrevOp::Vbr(w))
            }
            3 => Ok(AbbrevOp::Array(Box::new(AbbrevOp::Literal(0)))),
            4 => Ok(AbbrevOp::Char6),
            5 => Ok(AbbrevOp::Blob),
            other => Err(AlError::parse(
                "shader::dxil",
                format!("unknown abbreviation encoding {other}"),
            )),
        }
    }

    fn read_abbrev_def_llvm(&mut self, end_bits: usize) -> Result<AbbrevDef, AlError> {
        let num_ops = self.read_vbr(5, end_bits)? as usize;
        if num_ops == 0 || num_ops > 256 {
            return Err(AlError::parse(
                "shader::dxil",
                format!("invalid DEFINE_ABBREV operand count {num_ops}"),
            ));
        }
        let mut ops = Vec::with_capacity(num_ops);
        let mut i = 0usize;
        while i < num_ops {
            let is_literal = self.read_bits(1, end_bits)?;
            if is_literal != 0 {
                let lit = self.read_vbr(8, end_bits)?;
                ops.push(AbbrevOp::Literal(lit));
                i += 1;
                continue;
            }
            let enc = self.read_bits(3, end_bits)?;
            match enc {
                1 => {
                    let w = self.read_vbr(5, end_bits)? as u32;
                    if w > 64 {
                        return Err(AlError::parse("shader::dxil", "Fixed width > 64"));
                    }
                    ops.push(AbbrevOp::Fixed(w));
                    i += 1;
                }
                2 => {
                    let w = self.read_vbr(5, end_bits)? as u32;
                    if !(2..=32).contains(&w) {
                        return Err(AlError::parse("shader::dxil", "VBR width invalid"));
                    }
                    ops.push(AbbrevOp::Vbr(w));
                    i += 1;
                }
                3 => {
                    if i + 2 != num_ops {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Array abbreviation operand must appear second-to-last",
                        ));
                    }
                    let elem = self.read_single_abbrev_op(end_bits)?;
                    if matches!(elem, AbbrevOp::Array(_) | AbbrevOp::Blob) {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Array element encoding cannot be Array or Blob",
                        ));
                    }
                    ops.push(AbbrevOp::Array(Box::new(elem)));
                    i += 2;
                }
                4 => {
                    ops.push(AbbrevOp::Char6);
                    i += 1;
                }
                5 => {
                    if i + 1 != num_ops {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "Blob abbreviation operand must appear last",
                        ));
                    }
                    ops.push(AbbrevOp::Blob);
                    i += 1;
                }
                other => {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("unknown abbreviation encoding {other}"),
                    ));
                }
            }
        }
        Ok(AbbrevDef { ops })
    }

    fn read_abbreviated_record(
        &mut self,
        def: &AbbrevDef,
        end_bits: usize,
        total_ops: &mut usize,
        total_blob_bytes: &mut usize,
    ) -> Result<BitcodeRecord, AlError> {
        if def.ops.is_empty() {
            return Err(AlError::parse("shader::dxil", "empty abbreviation"));
        }
        let code = self.read_abbrev_scalar(&def.ops[0], end_bits)? as u32;
        let mut ops = Vec::new();
        let mut blob = Vec::new();
        for op in &def.ops[1..] {
            match op {
                AbbrevOp::Array(elem_op) => {
                    let len = self.read_vbr(6, end_bits)? as usize;
                    let is_zero_bit =
                        matches!(&**elem_op, AbbrevOp::Literal(_) | AbbrevOp::Fixed(0));
                    let max_array_len = if is_zero_bit { 1024 } else { 262_144 };
                    if len > max_array_len {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "bitcode array length overflow",
                        ));
                    }
                    *total_ops = total_ops.saturating_add(len);
                    if *total_ops > MAX_TOTAL_BITCODE_OPS {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode total operand count exceeds safety limit",
                        ));
                    }
                    ops.reserve(len.min(1024));
                    for _ in 0..len {
                        ops.push(self.read_abbrev_scalar(elem_op, end_bits)?);
                    }
                }
                AbbrevOp::Blob => {
                    let len = self.read_vbr(6, end_bits)? as usize;
                    self.align_32(end_bits)?;
                    let byte_off = self.bit_pos >> 3;
                    let byte_end = byte_off
                        .checked_add(len)
                        .ok_or_else(|| AlError::parse("shader::dxil", "blob length overflow"))?;
                    if byte_end > end_bits / 8 || byte_end > self.data.len() {
                        return Err(AlError::parse("shader::dxil", "blob exceeds block bounds"));
                    }
                    *total_blob_bytes = total_blob_bytes.saturating_add(len);
                    if *total_blob_bytes > MAX_TOTAL_BLOB_BYTES {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode cumulative blob bytes exceed safety limit",
                        ));
                    }
                    blob = self.data[byte_off..byte_end].to_vec();
                    self.bit_pos = byte_end * 8;
                    self.align_32(end_bits)?;
                }
                scalar => {
                    *total_ops = total_ops.saturating_add(1);
                    if *total_ops > MAX_TOTAL_BITCODE_OPS {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "DXIL bitcode total operand count exceeds safety limit",
                        ));
                    }
                    ops.push(self.read_abbrev_scalar(scalar, end_bits)?);
                }
            }
        }
        Ok(BitcodeRecord { code, ops, blob })
    }
}

// ---- Parsed Bitcode Block Tree ----

#[derive(Debug, Clone)]
pub(super) enum BitcodeItem {
    Record(BitcodeRecord),
    Block(BitcodeBlock),
}

#[derive(Debug, Clone)]
pub(super) struct BitcodeBlock {
    pub(super) id: u32,
    pub(super) items: Vec<BitcodeItem>,
}

pub(super) fn parse_bitcode_stream(bytes: &[u8]) -> Result<Vec<BitcodeBlock>, AlError> {
    let mut r = BitstreamReader::new(bytes)?;
    let mut block_info_abbrevs: BTreeMap<u32, Vec<AbbrevDef>> = BTreeMap::new();
    let mut top_blocks = Vec::new();
    let mut record_count = 0usize;
    let mut total_ops = 0usize;
    let mut total_blob_bytes = 0usize;

    while r.bit_pos < r.total_bits {
        let total_bits = r.total_bits;
        let abbrev_id = r.read_bits(2, total_bits)? as u32;
        if abbrev_id != ENTER_SUBBLOCK {
            return Err(AlError::parse(
                "shader::dxil",
                format!("expected ENTER_SUBBLOCK at top level, got abbrev {abbrev_id}"),
            ));
        }
        let blk = parse_subblock(
            &mut r,
            total_bits,
            0,
            &mut block_info_abbrevs,
            &mut record_count,
            &mut total_ops,
            &mut total_blob_bytes,
        )?;
        if blk.id != BLOCKINFO_BLOCK_ID {
            top_blocks.push(blk);
        }
    }

    if top_blocks.is_empty() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL bitcode stream contains no MODULE_BLOCK",
        ));
    }
    Ok(top_blocks)
}

pub(super) fn parse_subblock(
    r: &mut BitstreamReader<'_>,
    parent_end_bits: usize,
    depth: usize,
    block_info_abbrevs: &mut BTreeMap<u32, Vec<AbbrevDef>>,
    record_count: &mut usize,
    total_ops: &mut usize,
    total_blob_bytes: &mut usize,
) -> Result<BitcodeBlock, AlError> {
    if depth >= MAX_BLOCK_DEPTH {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL bitcode block nesting exceeds safety limit",
        ));
    }
    let block_id = r.read_vbr(8, parent_end_bits)? as u32;
    let abbrev_width = r.read_vbr(4, parent_end_bits)? as u32;
    if !(2..=32).contains(&abbrev_width) {
        return Err(AlError::parse(
            "shader::dxil",
            format!("invalid block abbrev width {abbrev_width}"),
        ));
    }
    r.align_32(parent_end_bits)?;
    let len_words = r.read_bits(32, parent_end_bits)? as usize;
    let block_end_bits = r
        .bit_pos
        .checked_add(
            len_words
                .checked_mul(32)
                .ok_or_else(|| AlError::parse("shader::dxil", "block bit length overflow"))?,
        )
        .ok_or_else(|| AlError::parse("shader::dxil", "block end offset overflow"))?;
    if block_end_bits > parent_end_bits || block_end_bits > r.total_bits {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL subblock declared length exceeds parent bounds",
        ));
    }

    let mut local_abbrevs = block_info_abbrevs
        .get(&block_id)
        .cloned()
        .unwrap_or_default();
    let mut current_bid = 0u32;
    let mut items = Vec::new();

    loop {
        if r.bit_pos >= block_end_bits {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL block {block_id} missing END_BLOCK"),
            ));
        }
        *record_count += 1;
        if *record_count > MAX_RECORDS {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL record count exceeds safety limit",
            ));
        }
        let abbrev_id = r.read_bits(abbrev_width, block_end_bits)? as u32;
        match abbrev_id {
            END_BLOCK => {
                r.align_32(block_end_bits)?;
                if r.bit_pos < block_end_bits {
                    r.bit_pos = block_end_bits;
                }
                return Ok(BitcodeBlock {
                    id: block_id,
                    items,
                });
            }
            ENTER_SUBBLOCK => {
                let sub = parse_subblock(
                    r,
                    block_end_bits,
                    depth + 1,
                    block_info_abbrevs,
                    record_count,
                    total_ops,
                    total_blob_bytes,
                )?;
                if sub.id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Block(sub));
                }
            }
            DEFINE_ABBREV => {
                let def = r.read_abbrev_def_llvm(block_end_bits)?;
                if block_id == BLOCKINFO_BLOCK_ID {
                    let list = block_info_abbrevs.entry(current_bid).or_default();
                    if list.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "BLOCKINFO abbrev limit exceeded",
                        ));
                    }
                    list.push(def);
                } else {
                    if local_abbrevs.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AlError::parse(
                            "shader::dxil",
                            "block abbrev limit exceeded",
                        ));
                    }
                    local_abbrevs.push(def);
                }
            }
            UNABBREV_RECORD => {
                let code = r.read_vbr(6, block_end_bits)? as u32;
                let num_ops = r.read_vbr(6, block_end_bits)? as usize;
                if num_ops > 262_144 {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "unabbrev operand count overflow",
                    ));
                }
                *total_ops = total_ops.saturating_add(num_ops);
                if *total_ops > MAX_TOTAL_BITCODE_OPS {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "DXIL bitcode total operand count exceeds safety limit",
                    ));
                }
                let mut ops = Vec::with_capacity(num_ops.min(1024));
                for _ in 0..num_ops {
                    ops.push(r.read_vbr(6, block_end_bits)?);
                }
                if block_id == BLOCKINFO_BLOCK_ID
                    && code == BLOCKINFO_CODE_SETBID
                    && !ops.is_empty()
                {
                    current_bid = ops[0] as u32;
                } else if block_id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Record(BitcodeRecord {
                        code,
                        ops,
                        blob: Vec::new(),
                    }));
                }
            }
            idx => {
                let abbrev_idx = (idx - 4) as usize;
                let def = local_abbrevs.get(abbrev_idx).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxil",
                        format!("unknown abbreviation ID {idx} in block {block_id}"),
                    )
                })?;
                let rec =
                    r.read_abbreviated_record(def, block_end_bits, total_ops, total_blob_bytes)?;
                if block_id != BLOCKINFO_BLOCK_ID {
                    items.push(BitcodeItem::Record(rec));
                }
            }
        }
    }
}
