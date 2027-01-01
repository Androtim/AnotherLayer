//! Lexer and recursive-descent parser for SM5 HLSL source code.

use super::ast::*;
use super::HlslCompileError;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    IntLit(i64),
    UintLit(u64),
    Int64Lit(i64),
    Uint64Lit(u64),
    FloatLit(f32),
    StringLit(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Dot,
    Colon,
    Question,
    PlusPlus,
    MinusMinus,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Tilde,
    Bang,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    Ne,
    AndAnd,
    OrOr,
    Eq,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    span: Span,
}

const MAX_HLSL_TOKENS: usize = 262_144;

fn tokenize(src: &str, source_name: &str) -> Result<Vec<Token>, HlslCompileError> {
    let b = src.as_bytes();
    let mut toks = Vec::with_capacity((src.len() / 4).min(MAX_HLSL_TOKENS));
    let mut i = 0usize;
    let mut line = 1usize;
    let mut line_start = 0usize;

    while i < b.len() {
        if toks.len() >= MAX_HLSL_TOKENS {
            return Err(HlslCompileError::new(
                source_name,
                line,
                1,
                "X3000",
                format!("HLSL token count exceeds maximum limit ({MAX_HLSL_TOKENS})"),
            ));
        }
        let ch = b[i];
        if ch == b'\n' {
            line += 1;
            i += 1;
            line_start = i;
            continue;
        }
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let col = i - line_start + 1;
        let span = Span::new(line, col);

        // String literals (e.g. [domain("tri")], [patchconstantfunc("HSConst")])
        if ch == b'"' {
            i += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    s.push(b[i] as char);
                    i += 1;
                } else {
                    if b[i] == b'\n' {
                        line += 1;
                        line_start = i + 1;
                    }
                    s.push(b[i] as char);
                    i += 1;
                }
            }
            if i >= b.len() {
                return Err(HlslCompileError::new(
                    source_name,
                    line,
                    col,
                    "X3000",
                    "unterminated string literal",
                ));
            }
            i += 1;
            toks.push(Token {
                kind: TokKind::StringLit(s),
                span,
            });
            continue;
        }

        // Numbers: starts with digit OR `.` followed by digit
        if ch.is_ascii_digit() || (ch == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            if ch == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                let hex_start = i;
                while i < b.len() && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                if i == hex_start {
                    return Err(HlslCompileError::new(
                        source_name,
                        line,
                        col,
                        "X3000",
                        "invalid hex integer literal",
                    ));
                }
                let raw = u64::from_str_radix(&src[hex_start..i], 16).unwrap_or(0);
                let mut is_uint = false;
                let mut l_count = 0u32;
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    if b[i] == b'u' || b[i] == b'U' {
                        is_uint = true;
                    } else {
                        l_count += 1;
                    }
                    i += 1;
                }
                // Spec: HLSL/C 32-bit hex literals > 0x7FFF_FFFF are unsigned `uint`.
                // Explicit `LL`/`ULL` suffixes preserve 64-bit integer type even for small values.
                let kind = if l_count >= 2 {
                    if is_uint || raw > i64::MAX as u64 {
                        TokKind::Uint64Lit(raw)
                    } else {
                        TokKind::Int64Lit(raw as i64)
                    }
                } else if is_uint || raw > i32::MAX as u64 {
                    TokKind::UintLit(raw)
                } else {
                    TokKind::IntLit(raw as i64)
                };
                toks.push(Token { kind, span });
                continue;
            }

            let mut is_float = ch == b'.';
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' {
                is_float = true;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                is_float = true;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_end = i;
            let mut float_suffix = false;
            let mut uint_suffix = false;
            let mut l_count = 0u32;
            while i < b.len()
                && matches!(b[i], b'f' | b'F' | b'h' | b'H' | b'u' | b'U' | b'l' | b'L')
            {
                if matches!(b[i], b'f' | b'F' | b'h' | b'H') {
                    float_suffix = true;
                }
                if matches!(b[i], b'u' | b'U') {
                    uint_suffix = true;
                }
                if matches!(b[i], b'l' | b'L') {
                    l_count += 1;
                }
                i += 1;
            }
            let num_slice = &src[start..num_end];
            if is_float || float_suffix {
                let val = num_slice.parse::<f32>().map_err(|_| {
                    HlslCompileError::new(
                        source_name,
                        line,
                        col,
                        "X3000",
                        format!("invalid float literal `{num_slice}`"),
                    )
                })?;
                toks.push(Token {
                    kind: TokKind::FloatLit(val),
                    span,
                });
            } else {
                let val = num_slice.parse::<u64>().map_err(|_| {
                    HlslCompileError::new(
                        source_name,
                        line,
                        col,
                        "X3000",
                        format!("invalid integer literal `{num_slice}`"),
                    )
                })?;
                let kind = if l_count >= 2 {
                    if uint_suffix || val > i64::MAX as u64 {
                        TokKind::Uint64Lit(val)
                    } else {
                        TokKind::Int64Lit(val as i64)
                    }
                } else if uint_suffix {
                    TokKind::UintLit(val)
                } else {
                    TokKind::IntLit(val as i64)
                };
                toks.push(Token { kind, span });
            }
            continue;
        }

        if ch.is_ascii_alphabetic() || ch == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(Token {
                kind: TokKind::Ident(src[start..i].to_owned()),
                span,
            });
            continue;
        }

        // 3-char operators
        if let Some(three) = src.get(i..i + 3) {
            if let Some(kind) = match three {
                "<<=" => Some(TokKind::ShlEq),
                ">>=" => Some(TokKind::ShrEq),
                _ => None,
            } {
                toks.push(Token { kind, span });
                i += 3;
                continue;
            }
        }
        // 2-char operators
        if let Some(two) = src.get(i..i + 2) {
            if let Some(kind) = match two {
                "++" => Some(TokKind::PlusPlus),
                "--" => Some(TokKind::MinusMinus),
                "+=" => Some(TokKind::PlusEq),
                "-=" => Some(TokKind::MinusEq),
                "*=" => Some(TokKind::StarEq),
                "/=" => Some(TokKind::SlashEq),
                "%=" => Some(TokKind::PercentEq),
                "&=" => Some(TokKind::AmpEq),
                "|=" => Some(TokKind::PipeEq),
                "^=" => Some(TokKind::CaretEq),
                "<<" => Some(TokKind::Shl),
                ">>" => Some(TokKind::Shr),
                "<=" => Some(TokKind::Le),
                ">=" => Some(TokKind::Ge),
                "==" => Some(TokKind::EqEq),
                "!=" => Some(TokKind::Ne),
                "&&" => Some(TokKind::AndAnd),
                "||" => Some(TokKind::OrOr),
                _ => None,
            } {
                toks.push(Token { kind, span });
                i += 2;
                continue;
            }
        }

        let kind = match ch {
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b'{' => TokKind::LBrace,
            b'}' => TokKind::RBrace,
            b'[' => TokKind::LBracket,
            b']' => TokKind::RBracket,
            b';' => TokKind::Semi,
            b',' => TokKind::Comma,
            b'.' => TokKind::Dot,
            b':' => TokKind::Colon,
            b'?' => TokKind::Question,
            b'+' => TokKind::Plus,
            b'-' => TokKind::Minus,
            b'*' => TokKind::Star,
            b'/' => TokKind::Slash,
            b'%' => TokKind::Percent,
            b'~' => TokKind::Tilde,
            b'!' => TokKind::Bang,
            b'&' => TokKind::Amp,
            b'|' => TokKind::Pipe,
            b'^' => TokKind::Caret,
            b'<' => TokKind::Lt,
            b'>' => TokKind::Gt,
            b'=' => TokKind::Eq,
            other => {
                return Err(HlslCompileError::new(
                    source_name,
                    line,
                    col,
                    "X3000",
                    format!("unexpected character `{}`", other as char),
                ));
            }
        };
        toks.push(Token { kind, span });
        i += 1;
    }

    toks.push(Token {
        kind: TokKind::Eof,
        span: Span::new(line, 1),
    });
    Ok(toks)
}

pub(crate) fn dxr_builtin_const_u32(name: &str) -> Option<u32> {
    // Spec: DirectX Raytracing (DXR) 1.1 RAY_FLAG, COMMITTED_STATUS, and CANDIDATE_TYPE enumerations.
    match name {
        "RAY_FLAG_NONE" => Some(0x00),
        "RAY_FLAG_FORCE_OPAQUE" => Some(0x01),
        "RAY_FLAG_FORCE_NON_OPAQUE" => Some(0x02),
        "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH" => Some(0x04),
        "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER" => Some(0x08),
        "RAY_FLAG_CULL_BACK_FACING_TRIANGLES" => Some(0x10),
        "RAY_FLAG_CULL_FRONT_FACING_TRIANGLES" => Some(0x20),
        "RAY_FLAG_CULL_OPAQUE" => Some(0x40),
        "RAY_FLAG_CULL_NON_OPAQUE" => Some(0x80),
        "RAY_FLAG_SKIP_TRIANGLES" => Some(0x100),
        "RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES" => Some(0x200),
        "HIT_KIND_TRIANGLE_FRONT_FACE" => Some(0xFE),
        "HIT_KIND_TRIANGLE_BACK_FACE" => Some(0xFF),
        "COMMITTED_NOTHING" => Some(0),
        "COMMITTED_TRIANGLE_HIT" => Some(1),
        "COMMITTED_PROCEDURAL_PRIMITIVE_HIT" => Some(2),
        "CANDIDATE_NON_OPAQUE_TRIANGLE" => Some(0),
        "CANDIDATE_PROCEDURAL_PRIMITIVE" => Some(1),
        _ => None,
    }
}

fn parse_builtin_type_name(name: &str) -> Option<Ty> {
    match name {
        "void" => Some(Ty::Scalar(ScalarTy::Void)),
        "bool" => Some(Ty::Scalar(ScalarTy::Bool)),
        "int16_t" => Some(Ty::Scalar(ScalarTy::Int16)),
        "uint16_t" => Some(Ty::Scalar(ScalarTy::Uint16)),
        "float16_t" => Some(Ty::Scalar(ScalarTy::Float16)),
        "int" | "min16int" | "min12int" => Some(Ty::Scalar(ScalarTy::Int)),
        "uint" | "dword" | "min16uint" => Some(Ty::Scalar(ScalarTy::Uint)),
        "int64_t" => Some(Ty::Scalar(ScalarTy::Int64)),
        "uint64_t" => Some(Ty::Scalar(ScalarTy::Uint64)),
        "float" | "half" | "min16float" | "min10float" => Some(Ty::Scalar(ScalarTy::Float)),
        "double" => Some(Ty::Scalar(ScalarTy::Double)),
        "SamplerState" | "sampler" => Some(Ty::SamplerState { comparison: false }),
        "SamplerComparisonState" => Some(Ty::SamplerState { comparison: true }),
        "sampler1D" => Some(Ty::LegacySampler(LegacySamplerDim::D1)),
        "sampler2D" => Some(Ty::LegacySampler(LegacySamplerDim::D2)),
        "sampler3D" => Some(Ty::LegacySampler(LegacySamplerDim::D3)),
        "samplerCUBE" | "samplerCube" => Some(Ty::LegacySampler(LegacySamplerDim::Cube)),
        "ByteAddressBuffer" => Some(Ty::ByteAddressBuffer { rw: false }),
        "RWByteAddressBuffer" => Some(Ty::ByteAddressBuffer { rw: true }),
        "RaytracingAccelerationStructure" => Some(Ty::RaytracingAccelerationStructure),
        _ => {
            for (prefix, scalar) in [
                ("bool", ScalarTy::Bool),
                ("int64_t", ScalarTy::Int64),
                ("uint64_t", ScalarTy::Uint64),
                ("int16_t", ScalarTy::Int16),
                ("uint16_t", ScalarTy::Uint16),
                ("float16_t", ScalarTy::Float16),
                ("int", ScalarTy::Int),
                ("min16int", ScalarTy::Int),
                ("min12int", ScalarTy::Int),
                ("uint", ScalarTy::Uint),
                ("min16uint", ScalarTy::Uint),
                ("float", ScalarTy::Float),
                ("half", ScalarTy::Float),
                ("min16float", ScalarTy::Float),
                ("min10float", ScalarTy::Float),
                ("double", ScalarTy::Double),
            ] {
                if let Some(rest) = name.strip_prefix(prefix) {
                    if let Ok(n) = rest.parse::<u8>() {
                        if n == 1 {
                            return Some(Ty::Scalar(scalar));
                        }
                        if (2..=4).contains(&n) {
                            return Some(Ty::Vec(scalar, n));
                        }
                    }
                    if let Some((r_s, c_s)) = rest.split_once('x') {
                        if let (Ok(r), Ok(c)) = (r_s.parse::<u8>(), c_s.parse::<u8>()) {
                            if (2..=4).contains(&r) && (2..=4).contains(&c) {
                                return Some(Ty::Mat {
                                    elem: scalar,
                                    rows: r,
                                    cols: c,
                                    row_major: false,
                                });
                            }
                        }
                    }
                }
            }
            None
        }
    }
}

fn split_semantic(raw: &str) -> Semantic {
    let bytes = raw.as_bytes();
    let mut split = bytes.len();
    while split > 0 && bytes[split - 1].is_ascii_digit() {
        split -= 1;
    }
    if split > 0 && split < bytes.len() {
        let idx = raw[split..].parse::<u32>().unwrap_or(0);
        Semantic {
            name: raw[..split].to_owned(),
            index: idx,
        }
    } else {
        Semantic {
            name: raw.to_owned(),
            index: 0,
        }
    }
}

type FieldBinding = (Option<Semantic>, Option<(u32, u8)>);

const MAX_PARSE_DEPTH: usize = 64;
const MAX_HLSL_ARRAY_LEN: usize = 65_536;
const MAX_HLSL_ARRAY_DIMS: usize = 8;
const MAX_CHAIN_DEPTH: usize = 256;
const MAX_CONST_EVAL_DEPTH: usize = 128;

struct Parser<'a> {
    source_name: &'a str,
    toks: Vec<Token>,
    pos: usize,
    struct_names: BTreeSet<String>,
    typedefs: BTreeMap<String, Ty>,
    const_ints: BTreeMap<String, i64>,
    default_row_major: bool,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn enter_depth(&mut self, span: Span) -> Result<(), HlslCompileError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.err(
                span,
                "X3000",
                format!("HLSL nesting depth exceeds maximum limit ({MAX_PARSE_DEPTH})"),
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn cur(&self) -> &Token {
        self.toks
            .get(self.pos)
            .unwrap_or_else(|| self.toks.last().unwrap())
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.toks
            .get(self.pos + offset)
            .unwrap_or_else(|| self.toks.last().unwrap())
    }

    fn err(&self, span: Span, code: &'static str, msg: impl Into<String>) -> HlslCompileError {
        HlslCompileError::new(self.source_name, span.line, span.col, code, msg)
    }

    fn expect(&mut self, expected: &TokKind, what: &str) -> Result<Span, HlslCompileError> {
        let tok = self.cur().clone();
        if &tok.kind == expected {
            self.pos += 1;
            Ok(tok.span)
        } else {
            Err(self.err(
                tok.span,
                "X3000",
                format!("expected {what}, found `{:?}`", tok.kind),
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), HlslCompileError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokKind::Ident(s) => {
                self.pos += 1;
                Ok((s, tok.span))
            }
            _ => Err(self.err(
                tok.span,
                "X3000",
                format!("expected {what}, found `{:?}`", tok.kind),
            )),
        }
    }

    fn eat(&mut self, kind: &TokKind) -> bool {
        if &self.cur().kind == kind {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn is_type_keyword(&self, name: &str) -> bool {
        parse_builtin_type_name(name).is_some()
            || matches!(
                name,
                "Texture1D"
                    | "Texture1DArray"
                    | "Texture2D"
                    | "Texture2DArray"
                    | "Texture3D"
                    | "TextureCube"
                    | "TextureCubeArray"
                    | "Texture2DMS"
                    | "Texture2DMSArray"
                    | "RWTexture1D"
                    | "RWTexture1DArray"
                    | "RWTexture2D"
                    | "RWTexture2DArray"
                    | "RWTexture3D"
                    | "Buffer"
                    | "RWBuffer"
                    | "StructuredBuffer"
                    | "RWStructuredBuffer"
                    | "AppendStructuredBuffer"
                    | "ConsumeStructuredBuffer"
                    | "ConstantBuffer"
                    | "PointStream"
                    | "LineStream"
                    | "TriangleStream"
                    | "InputPatch"
                    | "OutputPatch"
                    | "RayQuery"
                    | "vector"
                    | "matrix"
            )
            || self.struct_names.contains(name)
            || self.typedefs.contains_key(name)
    }

    fn parse_attrs(&mut self) -> Result<Vec<Attr>, HlslCompileError> {
        let mut attrs = Vec::new();
        while matches!(self.cur().kind, TokKind::LBracket) {
            let span = self.cur().span;
            self.pos += 1;
            let (name, _) = self.expect_ident("attribute name")?;
            let mut args = Vec::new();
            let mut str_args = Vec::new();
            let mut float_args = Vec::new();
            if self.eat(&TokKind::LParen) {
                if !matches!(self.cur().kind, TokKind::RParen) {
                    loop {
                        match self.cur().kind.clone() {
                            TokKind::StringLit(s) => {
                                self.pos += 1;
                                str_args.push(s);
                            }
                            TokKind::FloatLit(f) => {
                                self.pos += 1;
                                float_args.push(f);
                            }
                            TokKind::Minus
                                if matches!(
                                    self.toks.get(self.pos + 1).map(|t| &t.kind),
                                    Some(TokKind::FloatLit(_))
                                ) =>
                            {
                                self.pos += 1;
                                if let TokKind::FloatLit(f) = self.cur().kind {
                                    self.pos += 1;
                                    float_args.push(-f);
                                }
                            }
                            _ => {
                                let e = self.parse_assign()?;
                                let v = eval_const_i64_with(&e, &self.const_ints).ok_or_else(
                                    || {
                                        self.err(
                                            e.span,
                                            "X3000",
                                            "attribute argument must be constant integer, float, or string",
                                        )
                                    },
                                )?;
                                args.push(v);
                            }
                        }
                        if !self.eat(&TokKind::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RParen, "`)`")?;
            }
            self.expect(&TokKind::RBracket, "`]`")?;
            attrs.push(Attr {
                name,
                args,
                str_args,
                float_args,
                _span: span,
            });
        }
        Ok(attrs)
    }

    fn parse_type(&mut self) -> Result<Ty, HlslCompileError> {
        let (ty, _) = self.parse_type_with_norm()?;
        Ok(ty)
    }

    fn parse_ray_query_flags_or(&mut self) -> Result<u32, HlslCompileError> {
        let mut lhs = self.parse_ray_query_flags_xor()?;
        while self.eat(&TokKind::Pipe) {
            lhs |= self.parse_ray_query_flags_xor()?;
        }
        Ok(lhs)
    }

    fn parse_ray_query_flags_xor(&mut self) -> Result<u32, HlslCompileError> {
        let mut lhs = self.parse_ray_query_flags_and()?;
        while self.eat(&TokKind::Caret) {
            lhs ^= self.parse_ray_query_flags_and()?;
        }
        Ok(lhs)
    }

    fn parse_ray_query_flags_and(&mut self) -> Result<u32, HlslCompileError> {
        let mut lhs = self.parse_ray_query_flags_primary()?;
        while self.eat(&TokKind::Amp) {
            lhs &= self.parse_ray_query_flags_primary()?;
        }
        Ok(lhs)
    }

    fn parse_ray_query_flags_primary(&mut self) -> Result<u32, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            if self.eat(&TokKind::Tilde) {
                return Ok(!self.parse_ray_query_flags_primary()?);
            }
            if self.eat(&TokKind::LParen) {
                let v = self.parse_ray_query_flags_or()?;
                self.expect(&TokKind::RParen, "`)`")?;
                return Ok(v);
            }
            let span = self.cur().span;
            match self.cur().kind.clone() {
                TokKind::UintLit(u) | TokKind::Uint64Lit(u) => {
                    self.pos += 1;
                    Ok(u as u32)
                }
                TokKind::IntLit(i) | TokKind::Int64Lit(i) => {
                    self.pos += 1;
                    Ok(i as u32)
                }
                TokKind::Ident(ref name) => {
                    if let Some(v) = dxr_builtin_const_u32(name) {
                        self.pos += 1;
                        Ok(v)
                    } else if let Some(&v) = self.const_ints.get(name) {
                        self.pos += 1;
                        Ok(v as u32)
                    } else {
                        Err(self.err(
                            span,
                            "X3004",
                            format!("unknown RayQuery flag constant `{name}`"),
                        ))
                    }
                }
                other => Err(self.err(
                    span,
                    "X3000",
                    format!("expected constant RayQuery flag expression, got {other:?}"),
                )),
            }
        })();
        self.leave_depth();
        res
    }

    fn parse_type_with_norm(&mut self) -> Result<(Ty, NormKind), HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = self.parse_type_with_norm_inner();
        self.leave_depth();
        res
    }

    fn parse_type_with_norm_inner(&mut self) -> Result<(Ty, NormKind), HlslCompileError> {
        let mut row_major = self.default_row_major;
        let mut norm = NormKind::None;
        loop {
            match &self.cur().kind {
                TokKind::Ident(s) if s == "row_major" => {
                    row_major = true;
                    self.pos += 1;
                }
                TokKind::Ident(s) if s == "column_major" => {
                    row_major = false;
                    self.pos += 1;
                }
                TokKind::Ident(s) if s == "unorm" => {
                    norm = NormKind::Unorm;
                    self.pos += 1;
                }
                TokKind::Ident(s) if s == "snorm" => {
                    norm = NormKind::Snorm;
                    self.pos += 1;
                }
                TokKind::Ident(s)
                    if matches!(
                        s.as_str(),
                        "const"
                            | "uniform"
                            | "precise"
                            | "volatile"
                            | "coherent"
                            | "globallycoherent"
                            | "struct"
                    ) =>
                {
                    self.pos += 1;
                }
                _ => break,
            }
        }
        let (name, span) = self.expect_ident("type name")?;
        if let Some(ty) = parse_builtin_type_name(&name) {
            return Ok((ty.with_row_major(row_major), norm));
        }
        match name.as_str() {
            "Texture1D" | "Texture1DArray" | "Texture2D" | "Texture2DArray" | "Texture3D"
            | "TextureCube" | "TextureCubeArray" | "Texture2DMS" | "Texture2DMSArray"
            | "RWTexture1D" | "RWTexture1DArray" | "RWTexture2D" | "RWTexture2DArray"
            | "RWTexture3D" | "Buffer" | "RWBuffer" => {
                let (elem, elem_norm) = if self.eat(&TokKind::Lt) {
                    let (t, en) = self.parse_type_with_norm()?;
                    if self.eat(&TokKind::Comma) {
                        // Optional constant sample count on Texture2DMS<T, N> / Texture2DMSArray<T, N>
                        // (advance without calling parse_expr(), which would consume `>` as a comparison op).
                        if matches!(
                            self.cur().kind,
                            TokKind::IntLit(_)
                                | TokKind::UintLit(_)
                                | TokKind::Int64Lit(_)
                                | TokKind::Uint64Lit(_)
                                | TokKind::Ident(_)
                        ) {
                            self.pos += 1;
                        }
                    }
                    self.expect(&TokKind::Gt, "`>`")?;
                    (t, en)
                } else {
                    (Ty::Vec(ScalarTy::Float, 4), NormKind::None)
                };
                let res_ty = match name.as_str() {
                    "Texture1D" => Ty::Texture1D(Box::new(elem)),
                    "Texture1DArray" => Ty::Texture1DArray(Box::new(elem)),
                    "Texture2D" => Ty::Texture2D(Box::new(elem)),
                    "Texture2DArray" => Ty::Texture2DArray(Box::new(elem)),
                    "Texture3D" => Ty::Texture3D(Box::new(elem)),
                    "TextureCube" => Ty::TextureCube(Box::new(elem)),
                    "TextureCubeArray" => Ty::TextureCubeArray(Box::new(elem)),
                    "Texture2DMS" => Ty::Texture2DMS(Box::new(elem)),
                    "Texture2DMSArray" => Ty::Texture2DMSArray(Box::new(elem)),
                    "RWTexture1D" => Ty::RwTexture1D(Box::new(elem)),
                    "RWTexture1DArray" => Ty::RwTexture1DArray(Box::new(elem)),
                    "RWTexture2D" => Ty::RwTexture2D(Box::new(elem)),
                    "RWTexture2DArray" => Ty::RwTexture2DArray(Box::new(elem)),
                    "RWTexture3D" => Ty::RwTexture3D(Box::new(elem)),
                    "RWBuffer" => Ty::RwBuffer(Box::new(elem)),
                    _ => Ty::Buffer(Box::new(elem)),
                };
                Ok((res_ty, elem_norm))
            }
            "StructuredBuffer"
            | "RWStructuredBuffer"
            | "AppendStructuredBuffer"
            | "ConsumeStructuredBuffer" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let base_elem = self.parse_type()?;
                let dims = self.parse_optional_array_dims()?;
                let elem = Self::wrap_array_dims(base_elem, &dims);
                self.expect(&TokKind::Gt, "`>`")?;
                let res_ty = match name.as_str() {
                    "StructuredBuffer" => Ty::StructuredBuffer(Box::new(elem)),
                    "RWStructuredBuffer" => Ty::RwStructuredBuffer(Box::new(elem)),
                    "AppendStructuredBuffer" => Ty::AppendStructuredBuffer(Box::new(elem)),
                    _ => Ty::ConsumeStructuredBuffer(Box::new(elem)),
                };
                Ok((res_ty, norm))
            }
            "ConstantBuffer" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let base_elem = self.parse_type()?;
                let dims = self.parse_optional_array_dims()?;
                let elem = Self::wrap_array_dims(base_elem, &dims);
                self.expect(&TokKind::Gt, "`>`")?;
                Ok((Ty::ConstantBuffer(Box::new(elem)), norm))
            }
            "PointStream" | "LineStream" | "TriangleStream" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let elem = self.parse_type()?;
                self.expect(&TokKind::Gt, "`>`")?;
                let res_ty = match name.as_str() {
                    "PointStream" => Ty::PointStream(Box::new(elem)),
                    "LineStream" => Ty::LineStream(Box::new(elem)),
                    _ => Ty::TriangleStream(Box::new(elem)),
                };
                Ok((res_ty, norm))
            }
            "InputPatch" | "OutputPatch" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let elem = self.parse_type()?;
                self.expect(&TokKind::Comma, "`,`")?;
                let n = match self.cur().kind {
                    TokKind::IntLit(v) | TokKind::Int64Lit(v) => {
                        self.pos += 1;
                        v.clamp(1, 32) as usize
                    }
                    TokKind::UintLit(v) | TokKind::Uint64Lit(v) => {
                        self.pos += 1;
                        (v as i64).clamp(1, 32) as usize
                    }
                    TokKind::Ident(ref s) => {
                        let v = self.const_ints.get(s).copied().unwrap_or(1);
                        self.pos += 1;
                        v.clamp(1, 32) as usize
                    }
                    _ => {
                        let s = self.cur().span;
                        return Err(self.err(
                            s,
                            "X3000",
                            "patch control point count must be an integer constant",
                        ));
                    }
                };
                self.expect(&TokKind::Gt, "`>`")?;
                Ok((
                    if name == "InputPatch" {
                        Ty::InputPatch(Box::new(elem), n)
                    } else {
                        Ty::OutputPatch(Box::new(elem), n)
                    },
                    norm,
                ))
            }
            "RayQuery" => {
                let flags = if self.eat(&TokKind::Lt) {
                    let f = self.parse_ray_query_flags_or()?;
                    self.expect(&TokKind::Gt, "`>`")?;
                    f
                } else {
                    0
                };
                Ok((Ty::RayQuery(flags), norm))
            }
            "vector" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let elem = self.parse_type()?;
                self.expect(&TokKind::Comma, "`,`")?;
                let n_expr = self.parse_add()?;
                let n = eval_const_i64_with(&n_expr, &self.const_ints)
                    .unwrap_or(4)
                    .clamp(1, 4) as u8;
                self.expect(&TokKind::Gt, "`>`")?;
                let s = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                Ok((if n == 1 { Ty::Scalar(s) } else { Ty::Vec(s, n) }, norm))
            }
            "matrix" => {
                self.expect(&TokKind::Lt, "`<`")?;
                let elem = self.parse_type()?;
                self.expect(&TokKind::Comma, "`,`")?;
                let r_e = self.parse_add()?;
                self.expect(&TokKind::Comma, "`,`")?;
                let c_e = self.parse_add()?;
                self.expect(&TokKind::Gt, "`>`")?;
                let r = eval_const_i64_with(&r_e, &self.const_ints)
                    .unwrap_or(4)
                    .clamp(2, 4) as u8;
                let c = eval_const_i64_with(&c_e, &self.const_ints)
                    .unwrap_or(4)
                    .clamp(2, 4) as u8;
                let s = elem.scalar_kind().unwrap_or(ScalarTy::Float);
                Ok((
                    Ty::Mat {
                        elem: s,
                        rows: r,
                        cols: c,
                        row_major,
                    },
                    norm,
                ))
            }
            other if self.struct_names.contains(other) => Ok((Ty::Struct(other.to_owned()), norm)),
            other if self.typedefs.contains_key(other) => {
                Ok((self.typedefs[other].clone().with_row_major(row_major), norm))
            }
            other => Err(self.err(span, "X3000", format!("unknown type `{other}`"))),
        }
    }

    fn parse_optional_semantic_or_packoffset(&mut self) -> Result<FieldBinding, HlslCompileError> {
        if !self.eat(&TokKind::Colon) {
            return Ok((None, None));
        }
        let (raw, raw_span) = self.expect_ident("semantic or packoffset")?;
        if raw == "packoffset" {
            self.expect(&TokKind::LParen, "`(`")?;
            let (reg_str, reg_span) = self.expect_ident("packoffset register (e.g. c0)")?;
            let slot_str = reg_str.strip_prefix('c').ok_or_else(|| {
                self.err(
                    reg_span,
                    "X3000",
                    format!("invalid packoffset register `{reg_str}`"),
                )
            })?;
            let slot: u32 = slot_str.parse().map_err(|_| {
                self.err(
                    reg_span,
                    "X3000",
                    format!("invalid packoffset register `{reg_str}`"),
                )
            })?;
            let mut comp = 0u8;
            if self.eat(&TokKind::Dot) {
                let (swiz, swiz_span) = self.expect_ident("packoffset component (x, y, z, w)")?;
                comp = match swiz.chars().next() {
                    Some('x' | 'r') => 0,
                    Some('y' | 'g') => 1,
                    Some('z' | 'b') => 2,
                    Some('w' | 'a') => 3,
                    _ => {
                        return Err(self.err(
                            swiz_span,
                            "X3000",
                            format!("invalid packoffset component `{swiz}`"),
                        ));
                    }
                };
            }
            self.expect(&TokKind::RParen, "`)`")?;
            return Ok((None, Some((slot, comp))));
        }
        let _ = raw_span;
        Ok((Some(split_semantic(&raw)), None))
    }

    fn parse_optional_semantic(&mut self) -> Result<Option<Semantic>, HlslCompileError> {
        if !self.eat(&TokKind::Colon) {
            return Ok(None);
        }
        let (raw, _) = self.expect_ident("semantic name")?;
        Ok(Some(split_semantic(&raw)))
    }

    fn parse_optional_register(&mut self) -> Result<Option<RegisterBind>, HlslCompileError> {
        if !self.eat(&TokKind::Colon) {
            return Ok(None);
        }
        let (kw, kw_span) = self.expect_ident("register")?;
        if kw != "register" {
            return Err(self.err(
                kw_span,
                "X3000",
                format!("expected `register`, found `{kw}`"),
            ));
        }
        self.expect(&TokKind::LParen, "`(`")?;
        let (reg_str, reg_span) = self.expect_ident("register slot (e.g. b0, t0, s0, u0)")?;
        let mut chars = reg_str.chars();
        let kind = chars.next().unwrap_or('\0');
        let slot: u32 = chars.as_str().parse().map_err(|_| {
            self.err(
                reg_span,
                "X3000",
                format!("invalid register specifier `{reg_str}`"),
            )
        })?;
        if !matches!(kind, 'b' | 't' | 's' | 'u') {
            return Err(self.err(
                reg_span,
                "X3000",
                format!("unsupported register kind `{reg_str}`"),
            ));
        }
        let mut space = 0u32;
        if self.eat(&TokKind::Comma) {
            let (sp_str, sp_span) = self.expect_ident("spaceN")?;
            if let Some(rest) = sp_str.strip_prefix("space") {
                space = rest
                    .parse()
                    .map_err(|_| self.err(sp_span, "X3000", format!("invalid space `{sp_str}`")))?;
            } else {
                return Err(self.err(
                    sp_span,
                    "X3000",
                    format!("expected `spaceN` in register binding, found `{sp_str}`"),
                ));
            }
        }
        self.expect(&TokKind::RParen, "`)`")?;
        Ok(Some(RegisterBind { kind, slot, space }))
    }

    fn parse_optional_array_dim(&mut self) -> Result<Option<usize>, HlslCompileError> {
        if !self.eat(&TokKind::LBracket) {
            return Ok(None);
        }
        let e = self.parse_assign()?;
        let len = eval_const_i64_with(&e, &self.const_ints)
            .ok_or_else(|| self.err(e.span, "X3000", "array length must be constant integer"))?;
        if len <= 0 {
            return Err(self.err(e.span, "X3000", "array length must be positive"));
        }
        if len as u64 > MAX_HLSL_ARRAY_LEN as u64 {
            return Err(self.err(
                e.span,
                "X3000",
                format!("array length {len} exceeds maximum limit ({MAX_HLSL_ARRAY_LEN})"),
            ));
        }
        self.expect(&TokKind::RBracket, "`]`")?;
        Ok(Some(len as usize))
    }

    fn validate_array_dims(&self, dims: &[usize], span: Span) -> Result<(), HlslCompileError> {
        if dims.len() > MAX_HLSL_ARRAY_DIMS {
            return Err(self.err(
                span,
                "X3000",
                format!(
                    "array dimension count {} exceeds maximum limit ({MAX_HLSL_ARRAY_DIMS})",
                    dims.len()
                ),
            ));
        }
        let mut total = 1usize;
        for &d in dims {
            total = total.saturating_mul(d);
            if total > MAX_HLSL_ARRAY_LEN {
                return Err(self.err(
                    span,
                    "X3000",
                    format!(
                        "total array element count exceeds maximum limit ({MAX_HLSL_ARRAY_LEN})"
                    ),
                ));
            }
        }
        Ok(())
    }

    fn parse_optional_array_dims_for_var(
        &mut self,
    ) -> Result<(Vec<usize>, bool), HlslCompileError> {
        let span = self.cur().span;
        let mut dims = Vec::new();
        let mut unsized_first = false;
        if self.eat(&TokKind::LBracket) {
            if self.eat(&TokKind::RBracket) {
                unsized_first = true;
            } else {
                let e = self.parse_assign()?;
                let len = eval_const_i64_with(&e, &self.const_ints).ok_or_else(|| {
                    self.err(e.span, "X3000", "array length must be constant integer")
                })?;
                if len <= 0 {
                    return Err(self.err(e.span, "X3000", "array length must be positive"));
                }
                if len as u64 > MAX_HLSL_ARRAY_LEN as u64 {
                    return Err(self.err(
                        e.span,
                        "X3000",
                        format!("array length {len} exceeds maximum limit ({MAX_HLSL_ARRAY_LEN})"),
                    ));
                }
                self.expect(&TokKind::RBracket, "`]`")?;
                dims.push(len as usize);
            }
        }
        while let Some(len) = self.parse_optional_array_dim()? {
            dims.push(len);
            self.validate_array_dims(&dims, span)?;
        }
        self.validate_array_dims(&dims, span)?;
        Ok((dims, unsized_first))
    }

    fn infer_unsized_array_len(
        elem_ty: &Ty,
        init: Option<&Expr>,
        span: Span,
    ) -> Result<usize, HlslCompileError> {
        if let Some(Expr {
            kind: ExprKind::InitList(elems),
            ..
        }) = init
        {
            if !elems.is_empty() {
                let all_scalar_like = elems.iter().all(|e| {
                    matches!(
                        &e.kind,
                        ExprKind::IntLit(_)
                            | ExprKind::UintLit(_)
                            | ExprKind::Int64Lit(_)
                            | ExprKind::Uint64Lit(_)
                            | ExprKind::FloatLit(_)
                            | ExprKind::BoolLit(_)
                            | ExprKind::Unary(
                                UnaryOp::Neg | UnaryOp::Pos | UnaryOp::BitNot | UnaryOp::LogNot,
                                _
                            )
                    )
                });
                let len = match elem_ty {
                    Ty::Vec(_, n) if all_scalar_like => elems.len().div_ceil(usize::from(*n)),
                    Ty::Mat { rows, cols, .. } if all_scalar_like => elems
                        .len()
                        .div_ceil(usize::from(*rows) * usize::from(*cols)),
                    _ => elems.len(),
                };
                if len > 0 {
                    return Ok(len);
                }
            }
        }
        Err(HlslCompileError::new(
            "",
            span.line,
            span.col,
            "X3000",
            "cannot infer length of unsized array without non-empty initializer",
        ))
    }

    fn parse_optional_array_dims(&mut self) -> Result<Vec<usize>, HlslCompileError> {
        let span = self.cur().span;
        let mut dims = Vec::new();
        while let Some(len) = self.parse_optional_array_dim()? {
            dims.push(len);
            self.validate_array_dims(&dims, span)?;
        }
        Ok(dims)
    }

    fn wrap_array_dims(mut ty: Ty, dims: &[usize]) -> Ty {
        for &len in dims.iter().rev() {
            ty = Ty::Array(Box::new(ty), len);
        }
        ty
    }

    fn parse_translation_unit(&mut self) -> Result<TranslationUnit, HlslCompileError> {
        let mut decls = Vec::new();
        while !matches!(self.cur().kind, TokKind::Eof) {
            while self.eat(&TokKind::Semi) {}
            if matches!(self.cur().kind, TokKind::Eof) {
                break;
            }
            let attrs = self.parse_attrs()?;
            match &self.cur().kind {
                TokKind::Ident(s) if s == "struct" => {
                    if let Some(sd) = self.parse_struct_decl()? {
                        decls.push(TopDecl::Struct(sd));
                    }
                }
                TokKind::Ident(s) if s == "cbuffer" || s == "tbuffer" => {
                    decls.push(TopDecl::CBuffer(self.parse_cbuffer_decl()?));
                }
                TokKind::Ident(s) if s == "typedef" => {
                    self.parse_typedef_decl()?;
                }
                _ => {
                    // Distinguish global var / resource vs function declaration.
                    let mut groupshared = false;
                    let mut is_static = false;
                    let mut is_const = false;
                    let mut globally_coherent = false;
                    loop {
                        match &self.cur().kind {
                            TokKind::Ident(s) if s == "groupshared" => {
                                groupshared = true;
                                self.pos += 1;
                            }
                            TokKind::Ident(s) if s == "static" => {
                                is_static = true;
                                self.pos += 1;
                            }
                            TokKind::Ident(s) if s == "const" => {
                                is_const = true;
                                self.pos += 1;
                            }
                            TokKind::Ident(s) if s == "globallycoherent" => {
                                globally_coherent = true;
                                self.pos += 1;
                            }
                            TokKind::Ident(s)
                                if matches!(
                                    s.as_str(),
                                    "precise" | "volatile" | "coherent" | "extern"
                                ) =>
                            {
                                self.pos += 1;
                            }
                            _ => break,
                        }
                    }
                    let (ty, elem_norm) = self.parse_type_with_norm()?;
                    let (name, span) = self.expect_ident("declaration identifier")?;
                    if matches!(self.cur().kind, TokKind::LParen) {
                        if let Some(func) = self.parse_function_tail(attrs, ty, name, span)? {
                            decls.push(TopDecl::Function(func));
                        }
                    } else if !is_static
                        && !is_const
                        && !groupshared
                        && matches!(
                            ty,
                            Ty::Texture1D(_)
                                | Ty::Texture1DArray(_)
                                | Ty::Texture2D(_)
                                | Ty::Texture2DArray(_)
                                | Ty::Texture3D(_)
                                | Ty::TextureCube(_)
                                | Ty::TextureCubeArray(_)
                                | Ty::Texture2DMS(_)
                                | Ty::Texture2DMSArray(_)
                                | Ty::RwTexture1D(_)
                                | Ty::RwTexture1DArray(_)
                                | Ty::RwTexture2D(_)
                                | Ty::RwTexture2DArray(_)
                                | Ty::RwTexture3D(_)
                                | Ty::Buffer(_)
                                | Ty::RwBuffer(_)
                                | Ty::SamplerState { .. }
                                | Ty::LegacySampler(_)
                                | Ty::StructuredBuffer(_)
                                | Ty::RwStructuredBuffer(_)
                                | Ty::AppendStructuredBuffer(_)
                                | Ty::ConsumeStructuredBuffer(_)
                                | Ty::ConstantBuffer(_)
                                | Ty::ByteAddressBuffer { .. }
                                | Ty::RaytracingAccelerationStructure
                        )
                    {
                        let mut cur_name = name;
                        let mut cur_span = span;
                        loop {
                            let array_len = self.parse_optional_array_dim()?;
                            let register = self.parse_optional_register()?;
                            decls.push(TopDecl::Resource(ResourceDecl {
                                ty: ty.clone(),
                                name: cur_name,
                                array_len,
                                register,
                                globally_coherent,
                                elem_norm,
                                span: cur_span,
                            }));
                            if !self.eat(&TokKind::Comma) {
                                break;
                            }
                            let (next_name, next_span) =
                                self.expect_ident("resource declaration identifier")?;
                            cur_name = next_name;
                            cur_span = next_span;
                        }
                        self.expect(&TokKind::Semi, "`;`")?;
                    } else {
                        let mut cur_name = name;
                        let mut cur_span = span;
                        loop {
                            let (dims, unsized_first) = self.parse_optional_array_dims_for_var()?;
                            let init = if self.eat(&TokKind::Eq) {
                                Some(self.parse_var_init_expr()?)
                            } else {
                                None
                            };
                            let (item_ty, array_len) = if unsized_first {
                                let elem_ty = Self::wrap_array_dims(ty.clone(), &dims);
                                let inferred = Self::infer_unsized_array_len(
                                    &elem_ty,
                                    init.as_ref(),
                                    cur_span,
                                )
                                .map_err(|_| {
                                    self.err(
                                        cur_span,
                                        "X3000",
                                        "cannot infer length of unsized array without non-empty initializer",
                                    )
                                })?;
                                (elem_ty, Some(inferred))
                            } else if dims.len() > 1 {
                                (Self::wrap_array_dims(ty.clone(), &dims[1..]), Some(dims[0]))
                            } else {
                                (ty.clone(), dims.first().copied())
                            };
                            if is_const
                                && array_len.is_none()
                                && matches!(
                                    item_ty,
                                    Ty::Scalar(ScalarTy::Int | ScalarTy::Uint | ScalarTy::Bool)
                                )
                            {
                                if let Some(ref ie) = init {
                                    if let Some(v) = eval_const_i64_with(ie, &self.const_ints) {
                                        self.const_ints.insert(cur_name.clone(), v);
                                    }
                                }
                            }
                            decls.push(TopDecl::GlobalVar(GlobalVarDecl {
                                ty: item_ty,
                                name: cur_name,
                                array_len,
                                groupshared,
                                is_static,
                                is_const,
                                init,
                                span: cur_span,
                            }));
                            if !self.eat(&TokKind::Comma) {
                                break;
                            }
                            let (next_name, next_span) =
                                self.expect_ident("variable declaration identifier")?;
                            cur_name = next_name;
                            cur_span = next_span;
                        }
                        self.expect(&TokKind::Semi, "`;`")?;
                    }
                }
            }
        }
        validate_no_cyclic_structs(&decls, self.source_name)?;
        Ok(TranslationUnit { decls })
    }

    fn parse_typedef_decl(&mut self) -> Result<(), HlslCompileError> {
        self.pos += 1; // "typedef"
        let base_ty = self.parse_type()?;
        loop {
            let (alias_name, _) = self.expect_ident("typedef alias name")?;
            let dims = self.parse_optional_array_dims()?;
            let resolved = Self::wrap_array_dims(base_ty.clone(), &dims);
            self.typedefs.insert(alias_name, resolved);
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.expect(&TokKind::Semi, "`;`")?;
        Ok(())
    }

    fn parse_struct_decl(&mut self) -> Result<Option<StructDecl>, HlslCompileError> {
        let span = self.cur().span;
        self.pos += 1; // "struct"
        let (name, _) = self.expect_ident("struct name")?;
        if self.eat(&TokKind::Semi) {
            // Forward struct declaration: `struct Foo;`
            self.struct_names.insert(name);
            return Ok(None);
        }
        let parent = if self.eat(&TokKind::Colon) {
            let (base, _) = self.expect_ident("base struct name")?;
            Some(base)
        } else {
            None
        };
        self.struct_names.insert(name.clone());
        self.expect(&TokKind::LBrace, "`{`")?;
        let (fields, methods) = self.parse_struct_body()?;
        self.expect(&TokKind::RBrace, "`}`")?;
        let _ = self.eat(&TokKind::Semi);
        Ok(Some(StructDecl {
            name,
            parent,
            fields,
            methods,
            span,
        }))
    }

    fn parse_struct_body(
        &mut self,
    ) -> Result<(Vec<FieldDecl>, Vec<FunctionDecl>), HlslCompileError> {
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof) {
            if self.eat(&TokKind::Semi) {
                continue;
            }
            let mut attrs = self.parse_attrs()?;
            let mut is_per_primitive = attrs
                .iter()
                .any(|a| a.name.eq_ignore_ascii_case("perprimitive"));
            let _ = &mut attrs;
            let mut flat = false;
            let mut nopersp = false;
            let mut centroid = false;
            let mut sample = false;
            let mut is_static = false;
            while let TokKind::Ident(s) = &self.cur().kind {
                match s.as_str() {
                    "nointerpolation" => {
                        flat = true;
                        self.pos += 1;
                    }
                    "perprimitive" | "PerPrimitive" => {
                        is_per_primitive = true;
                        flat = true;
                        self.pos += 1;
                    }
                    "noperspective" => {
                        nopersp = true;
                        self.pos += 1;
                    }
                    "centroid" => {
                        centroid = true;
                        self.pos += 1;
                    }
                    "sample" => {
                        sample = true;
                        self.pos += 1;
                    }
                    "static" => {
                        is_static = true;
                        self.pos += 1;
                    }
                    "linear" | "precise" | "inline" => {
                        self.pos += 1;
                    }
                    _ => break,
                }
            }
            let interp = Self::resolve_interp_mode(flat, nopersp, centroid, sample);
            let base_ty = self.parse_type()?;
            let (first_name, first_span) = self.expect_ident("field or method name")?;
            if matches!(self.cur().kind, TokKind::LParen) {
                if let Some(m) =
                    self.parse_method_tail(attrs, base_ty, first_name, first_span, is_static)?
                {
                    methods.push(m);
                }
                continue;
            }
            let mut cur_name = first_name;
            let mut cur_span = first_span;
            loop {
                let dims = self.parse_optional_array_dims()?;
                let (ty, array_len) = if dims.len() > 1 {
                    (
                        Self::wrap_array_dims(base_ty.clone(), &dims[1..]),
                        Some(dims[0]),
                    )
                } else {
                    (base_ty.clone(), dims.first().copied())
                };
                let (semantic, packoffset) = self.parse_optional_semantic_or_packoffset()?;
                fields.push(FieldDecl {
                    ty,
                    name: cur_name,
                    array_len,
                    semantic,
                    packoffset,
                    interp,
                    is_per_primitive,
                    _span: cur_span,
                });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
                let (next_name, next_span) = self.expect_ident("field name")?;
                cur_name = next_name;
                cur_span = next_span;
            }
            self.expect(&TokKind::Semi, "`;`")?;
        }
        Ok((fields, methods))
    }

    fn parse_cbuffer_decl(&mut self) -> Result<CBufferDecl, HlslCompileError> {
        let span = self.cur().span;
        self.pos += 1; // "cbuffer"
        let (name, _) = self.expect_ident("cbuffer name")?;
        let register = self.parse_optional_register()?;
        self.expect(&TokKind::LBrace, "`{`")?;
        let fields = self.parse_field_list()?;
        self.expect(&TokKind::RBrace, "`}`")?;
        let _ = self.eat(&TokKind::Semi);
        Ok(CBufferDecl {
            name,
            register,
            fields,
            span,
        })
    }

    fn resolve_interp_mode(flat: bool, nopersp: bool, centroid: bool, sample: bool) -> InterpMode {
        if flat {
            InterpMode::NoInterpolation
        } else if nopersp && sample {
            InterpMode::LinearNoPerspectiveSample
        } else if nopersp && centroid {
            InterpMode::LinearNoPerspectiveCentroid
        } else if nopersp {
            InterpMode::LinearNoPerspective
        } else if sample {
            InterpMode::LinearSample
        } else if centroid {
            InterpMode::LinearCentroid
        } else {
            InterpMode::Linear
        }
    }

    fn parse_field_list(&mut self) -> Result<Vec<FieldDecl>, HlslCompileError> {
        let mut fields = Vec::new();
        while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof) {
            if self.eat(&TokKind::Semi) {
                continue;
            }
            let mut flat = false;
            let mut nopersp = false;
            let mut centroid = false;
            let mut sample = false;
            while let TokKind::Ident(s) = &self.cur().kind {
                match s.as_str() {
                    "nointerpolation" => {
                        flat = true;
                        self.pos += 1;
                    }
                    "noperspective" => {
                        nopersp = true;
                        self.pos += 1;
                    }
                    "centroid" => {
                        centroid = true;
                        self.pos += 1;
                    }
                    "sample" => {
                        sample = true;
                        self.pos += 1;
                    }
                    "linear" | "precise" => {
                        self.pos += 1;
                    }
                    _ => break,
                }
            }
            let interp = Self::resolve_interp_mode(flat, nopersp, centroid, sample);
            let base_ty = self.parse_type()?;
            loop {
                let (name, span) = self.expect_ident("field name")?;
                let dims = self.parse_optional_array_dims()?;
                let (ty, array_len) = if dims.len() > 1 {
                    (
                        Self::wrap_array_dims(base_ty.clone(), &dims[1..]),
                        Some(dims[0]),
                    )
                } else {
                    (base_ty.clone(), dims.first().copied())
                };
                let (semantic, packoffset) = self.parse_optional_semantic_or_packoffset()?;
                fields.push(FieldDecl {
                    ty,
                    name,
                    array_len,
                    semantic,
                    packoffset,
                    interp,
                    is_per_primitive: false,
                    _span: span,
                });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::Semi, "`;`")?;
        }
        Ok(fields)
    }

    fn parse_function_tail(
        &mut self,
        attrs: Vec<Attr>,
        ret_ty: Ty,
        name: String,
        span: Span,
    ) -> Result<Option<FunctionDecl>, HlslCompileError> {
        self.parse_function_tail_inner(attrs, ret_ty, name, span, false)
    }

    fn parse_method_tail(
        &mut self,
        attrs: Vec<Attr>,
        ret_ty: Ty,
        name: String,
        span: Span,
        is_static_method: bool,
    ) -> Result<Option<FunctionDecl>, HlslCompileError> {
        self.parse_function_tail_inner(attrs, ret_ty, name, span, is_static_method)
    }

    fn parse_function_tail_inner(
        &mut self,
        attrs: Vec<Attr>,
        ret_ty: Ty,
        name: String,
        span: Span,
        is_static_method: bool,
    ) -> Result<Option<FunctionDecl>, HlslCompileError> {
        self.expect(&TokKind::LParen, "`(`")?;
        let mut params = Vec::new();
        if !matches!(self.cur().kind, TokKind::RParen) {
            loop {
                let p_attrs = self.parse_attrs()?;
                let mut is_per_primitive = p_attrs
                    .iter()
                    .any(|a| a.name.eq_ignore_ascii_case("perprimitive"));
                let mut dir = ParamDir::In;
                let mut flat = false;
                let mut nopersp = false;
                let mut centroid = false;
                let mut sample = false;
                let mut gs_prim = None;
                let mut mesh_kind = MeshParamKind::None;
                while let TokKind::Ident(s) = &self.cur().kind {
                    match s.as_str() {
                        "perprimitive" | "PerPrimitive" => {
                            is_per_primitive = true;
                            flat = true;
                            self.pos += 1;
                        }
                        "in" => {
                            dir = ParamDir::In;
                            self.pos += 1;
                        }
                        "out" => {
                            dir = ParamDir::Out;
                            self.pos += 1;
                        }
                        "inout" => {
                            dir = ParamDir::InOut;
                            self.pos += 1;
                        }
                        "payload" => {
                            mesh_kind = MeshParamKind::Payload;
                            self.pos += 1;
                        }
                        "vertices" => {
                            mesh_kind = MeshParamKind::Vertices;
                            self.pos += 1;
                        }
                        "indices" => {
                            mesh_kind = MeshParamKind::Indices;
                            self.pos += 1;
                        }
                        "primitives" => {
                            mesh_kind = MeshParamKind::Primitives;
                            self.pos += 1;
                        }
                        "point" => {
                            gs_prim = Some(GsInputPrim::Point);
                            self.pos += 1;
                        }
                        "line" => {
                            gs_prim = Some(GsInputPrim::Line);
                            self.pos += 1;
                        }
                        "triangle" => {
                            gs_prim = Some(GsInputPrim::Triangle);
                            self.pos += 1;
                        }
                        "lineadj" => {
                            gs_prim = Some(GsInputPrim::LineAdj);
                            self.pos += 1;
                        }
                        "triangleadj" => {
                            gs_prim = Some(GsInputPrim::TriangleAdj);
                            self.pos += 1;
                        }
                        "nointerpolation" => {
                            flat = true;
                            self.pos += 1;
                        }
                        "noperspective" => {
                            nopersp = true;
                            self.pos += 1;
                        }
                        "centroid" => {
                            centroid = true;
                            self.pos += 1;
                        }
                        "sample" => {
                            sample = true;
                            self.pos += 1;
                        }
                        "linear" | "uniform" | "precise" => {
                            self.pos += 1;
                        }
                        _ => break,
                    }
                }
                let interp = Self::resolve_interp_mode(flat, nopersp, centroid, sample);
                let p_ty = self.parse_type()?;
                if p_ty.is_void() && params.is_empty() && matches!(self.cur().kind, TokKind::RParen)
                {
                    break;
                }
                let (p_name, p_span) = if matches!(
                    self.cur().kind,
                    TokKind::Comma | TokKind::RParen | TokKind::Colon
                ) {
                    (format!("__unnamed_param_{}", params.len()), self.cur().span)
                } else {
                    self.expect_ident("parameter name")?
                };
                let arr_dims = self.parse_optional_array_dims()?;
                let p_ty = Self::wrap_array_dims(p_ty, &arr_dims);
                let semantic = self.parse_optional_semantic()?;
                params.push(ParamDecl {
                    dir,
                    interp,
                    is_per_primitive,
                    gs_prim,
                    mesh_kind,
                    ty: p_ty,
                    name: p_name,
                    semantic,
                    span: p_span,
                });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen, "`)`")?;
        let is_const_method = if matches!(&self.cur().kind, TokKind::Ident(s) if s == "const") {
            self.pos += 1;
            true
        } else {
            false
        };
        let ret_semantic = self.parse_optional_semantic()?;
        if self.eat(&TokKind::Semi) {
            // Forward function declaration.
            return Ok(None);
        }
        self.expect(&TokKind::LBrace, "`{`")?;
        let body = self.parse_block_stmts()?;
        Ok(Some(FunctionDecl {
            attrs,
            ret_ty,
            name,
            params,
            ret_semantic,
            body,
            is_const_method,
            is_static_method,
            span,
        }))
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            let mut stmts = Vec::new();
            while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof) {
                stmts.push(self.parse_stmt()?);
            }
            self.expect(&TokKind::RBrace, "`}`")?;
            Ok(stmts)
        })();
        self.leave_depth();
        res
    }

    fn looks_like_var_decl(&self) -> bool {
        let mut idx = self.pos;
        while let Some(tok) = self.toks.get(idx) {
            if let TokKind::Ident(s) = &tok.kind {
                if matches!(
                    s.as_str(),
                    "const"
                        | "static"
                        | "row_major"
                        | "column_major"
                        | "uniform"
                        | "groupshared"
                        | "precise"
                        | "volatile"
                        | "coherent"
                        | "globallycoherent"
                        | "unorm"
                        | "snorm"
                        | "extern"
                ) {
                    idx += 1;
                    continue;
                }
                if !self.is_type_keyword(s) {
                    return false;
                }
                idx += 1;
                // Skip optional <...>
                if matches!(self.toks.get(idx).map(|t| &t.kind), Some(TokKind::Lt)) {
                    let mut depth = 1usize;
                    idx += 1;
                    while idx < self.toks.len() && depth > 0 {
                        match self.toks[idx].kind {
                            TokKind::Lt => depth += 1,
                            TokKind::Gt => depth -= 1,
                            TokKind::Eof => return false,
                            _ => {}
                        }
                        idx += 1;
                    }
                }
                return matches!(self.toks.get(idx).map(|t| &t.kind), Some(TokKind::Ident(_)));
            }
            return false;
        }
        false
    }

    fn parse_var_decl_core(&mut self) -> Result<(Ty, Vec<VarInitItem>), HlslCompileError> {
        while let TokKind::Ident(s) = &self.cur().kind {
            if matches!(s.as_str(), "static" | "groupshared" | "extern") {
                self.pos += 1;
            } else {
                break;
            }
        }
        let ty = self.parse_type()?;
        let mut items = Vec::new();
        loop {
            let (name, span) = self.expect_ident("variable name")?;
            let (dims, unsized_first) = self.parse_optional_array_dims_for_var()?;
            let init = if self.eat(&TokKind::Eq) {
                Some(self.parse_var_init_expr()?)
            } else {
                None
            };
            let (array_len, inner_dims) = if unsized_first {
                let elem_ty = Self::wrap_array_dims(ty.clone(), &dims);
                let inferred = Self::infer_unsized_array_len(&elem_ty, init.as_ref(), span)
                    .map_err(|_| {
                        self.err(
                            span,
                            "X3000",
                            "cannot infer length of unsized array without non-empty initializer",
                        )
                    })?;
                (Some(inferred), dims)
            } else {
                let array_len = dims.first().copied();
                let inner_dims = if dims.len() > 1 {
                    dims[1..].to_vec()
                } else {
                    Vec::new()
                };
                (array_len, inner_dims)
            };
            items.push(VarInitItem {
                name,
                array_len,
                inner_dims,
                init,
                span,
            });
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        Ok((ty, items))
    }

    fn parse_init_list(&mut self) -> Result<Expr, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        self.pos += 1; // `{`
        let res = (|| {
            let mut elems = Vec::new();
            while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof) {
                elems.push(self.parse_var_init_expr()?);
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::RBrace, "`}`")?;
            Ok(Expr::new(ExprKind::InitList(elems), span))
        })();
        self.leave_depth();
        res
    }

    fn parse_var_init_expr(&mut self) -> Result<Expr, HlslCompileError> {
        if matches!(self.cur().kind, TokKind::LBrace) {
            self.parse_init_list()
        } else {
            self.parse_assign()
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = self.parse_stmt_inner();
        self.leave_depth();
        res
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, HlslCompileError> {
        if self.eat(&TokKind::Semi) {
            return Ok(Stmt::Empty);
        }
        if matches!(self.cur().kind, TokKind::LBrace) {
            self.pos += 1;
            return Ok(Stmt::Block(self.parse_block_stmts()?));
        }

        let attrs = self.parse_attrs()?;
        let unroll = attrs.iter().any(|a| a.name == "unroll");

        match &self.cur().kind {
            TokKind::Ident(s) if s == "if" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::LParen, "`(`")?;
                let cond = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                let then_br = Box::new(self.parse_stmt()?);
                let else_br = if matches!(&self.cur().kind, TokKind::Ident(e) if e == "else") {
                    self.pos += 1;
                    Some(Box::new(self.parse_stmt()?))
                } else {
                    None
                };
                Ok(Stmt::If {
                    cond,
                    then_br,
                    else_br,
                    span,
                })
            }
            TokKind::Ident(s) if s == "for" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::LParen, "`(`")?;
                let init = if self.eat(&TokKind::Semi) {
                    ForInit::Empty
                } else if self.looks_like_var_decl() {
                    let (ty, items) = self.parse_var_decl_core()?;
                    self.expect(&TokKind::Semi, "`;`")?;
                    ForInit::VarDecl { ty, items }
                } else {
                    let e = self.parse_expr()?;
                    self.expect(&TokKind::Semi, "`;`")?;
                    ForInit::Expr(e)
                };
                let cond = if self.eat(&TokKind::Semi) {
                    None
                } else {
                    let e = self.parse_expr()?;
                    self.expect(&TokKind::Semi, "`;`")?;
                    Some(e)
                };
                let step = if self.eat(&TokKind::RParen) {
                    None
                } else {
                    let e = self.parse_expr()?;
                    self.expect(&TokKind::RParen, "`)`")?;
                    Some(e)
                };
                let body = Box::new(self.parse_stmt()?);
                Ok(Stmt::For {
                    unroll,
                    init,
                    cond,
                    step,
                    body,
                    span,
                })
            }
            TokKind::Ident(s) if s == "while" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::LParen, "`(`")?;
                let cond = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                let body = Box::new(self.parse_stmt()?);
                Ok(Stmt::While {
                    unroll,
                    cond,
                    body,
                    span,
                })
            }
            TokKind::Ident(s) if s == "do" => {
                let span = self.cur().span;
                self.pos += 1;
                let body = Box::new(self.parse_stmt()?);
                let (kw, kw_span) = self.expect_ident("`while`")?;
                if kw != "while" {
                    return Err(self.err(kw_span, "X3000", "expected `while` after `do`"));
                }
                self.expect(&TokKind::LParen, "`(`")?;
                let cond = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::DoWhile { body, cond, span })
            }
            TokKind::Ident(s) if s == "switch" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::LParen, "`(`")?;
                let expr = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                self.expect(&TokKind::LBrace, "`{`")?;
                let mut cases = Vec::new();
                while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof) {
                    let label = match &self.cur().kind {
                        TokKind::Ident(c) if c == "case" => {
                            self.pos += 1;
                            let ce = self.parse_assign()?;
                            let val =
                                eval_const_i64_with(&ce, &self.const_ints).ok_or_else(|| {
                                    self.err(
                                        ce.span,
                                        "X3000",
                                        "switch case must be constant integer",
                                    )
                                })?;
                            self.expect(&TokKind::Colon, "`:`")?;
                            Some(val)
                        }
                        TokKind::Ident(c) if c == "default" => {
                            self.pos += 1;
                            self.expect(&TokKind::Colon, "`:`")?;
                            None
                        }
                        _ => {
                            return Err(self.err(
                                self.cur().span,
                                "X3000",
                                "expected `case` or `default` inside `switch`",
                            ));
                        }
                    };
                    let mut stmts = Vec::new();
                    while !matches!(self.cur().kind, TokKind::RBrace | TokKind::Eof)
                        && !matches!(&self.cur().kind, TokKind::Ident(c) if c == "case" || c == "default")
                    {
                        stmts.push(self.parse_stmt()?);
                    }
                    cases.push((label, stmts));
                }
                self.expect(&TokKind::RBrace, "`}`")?;
                Ok(Stmt::Switch { expr, cases, span })
            }
            TokKind::Ident(s) if s == "break" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::Break(span))
            }
            TokKind::Ident(s) if s == "continue" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::Continue(span))
            }
            TokKind::Ident(s) if s == "discard" => {
                let span = self.cur().span;
                self.pos += 1;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::Discard(span))
            }
            TokKind::Ident(s) if s == "return" => {
                let span = self.cur().span;
                self.pos += 1;
                let expr = if self.eat(&TokKind::Semi) {
                    None
                } else {
                    let e = if matches!(self.cur().kind, TokKind::LBrace) {
                        self.parse_init_list()?
                    } else {
                        self.parse_expr()?
                    };
                    self.expect(&TokKind::Semi, "`;`")?;
                    Some(e)
                };
                Ok(Stmt::Return(expr, span))
            }
            _ if self.looks_like_var_decl() => {
                let (ty, items) = self.parse_var_decl_core()?;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::VarDecl { ty, items })
            }
            _ => {
                let e = self.parse_expr()?;
                self.expect(&TokKind::Semi, "`;`")?;
                Ok(Stmt::Expr(e))
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            let first = self.parse_assign()?;
            if !self.eat(&TokKind::Comma) {
                return Ok(first);
            }
            let mut exprs = vec![first];
            loop {
                exprs.push(self.parse_assign()?);
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            Ok(Expr::new(ExprKind::Comma(exprs), span))
        })();
        self.leave_depth();
        res
    }

    fn parse_assign(&mut self) -> Result<Expr, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            let lhs = self.parse_ternary()?;
            let op = match self.cur().kind {
                TokKind::Eq => Some(AssignOp::Set),
                TokKind::PlusEq => Some(AssignOp::Add),
                TokKind::MinusEq => Some(AssignOp::Sub),
                TokKind::StarEq => Some(AssignOp::Mul),
                TokKind::SlashEq => Some(AssignOp::Div),
                TokKind::PercentEq => Some(AssignOp::Rem),
                TokKind::AmpEq => Some(AssignOp::And),
                TokKind::PipeEq => Some(AssignOp::Or),
                TokKind::CaretEq => Some(AssignOp::Xor),
                TokKind::ShlEq => Some(AssignOp::Shl),
                TokKind::ShrEq => Some(AssignOp::Shr),
                _ => None,
            };
            if let Some(op) = op {
                let span = lhs.span;
                self.pos += 1;
                let rhs = if matches!(self.cur().kind, TokKind::LBrace) {
                    self.parse_init_list()?
                } else {
                    self.parse_assign()?
                };
                Ok(Expr::new(
                    ExprKind::Assign(op, Box::new(lhs), Box::new(rhs)),
                    span,
                ))
            } else {
                Ok(lhs)
            }
        })();
        self.leave_depth();
        res
    }

    fn parse_ternary(&mut self) -> Result<Expr, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            let cond = self.parse_log_or()?;
            if self.eat(&TokKind::Question) {
                let span = cond.span;
                let t = if matches!(self.cur().kind, TokKind::LBrace) {
                    self.parse_init_list()?
                } else {
                    self.parse_expr()?
                };
                self.expect(&TokKind::Colon, "`:`")?;
                let f = if matches!(self.cur().kind, TokKind::LBrace) {
                    self.parse_init_list()?
                } else {
                    self.parse_ternary()?
                };
                Ok(Expr::new(
                    ExprKind::Ternary(Box::new(cond), Box::new(t), Box::new(f)),
                    span,
                ))
            } else {
                Ok(cond)
            }
        })();
        self.leave_depth();
        res
    }

    fn parse_log_or(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_log_and()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::OrOr) {
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            let rhs = self.parse_log_and()?;
            lhs = Expr::new(
                ExprKind::Binary(BinaryOp::LogOr, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_bit_or()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::AndAnd) {
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            let rhs = self.parse_bit_or()?;
            lhs = Expr::new(
                ExprKind::Binary(BinaryOp::LogAnd, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_bit_xor()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Pipe) {
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            let rhs = self.parse_bit_xor()?;
            lhs = Expr::new(
                ExprKind::Binary(BinaryOp::BitOr, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_bit_and()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Caret) {
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            let rhs = self.parse_bit_and()?;
            lhs = Expr::new(
                ExprKind::Binary(BinaryOp::BitXor, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_eq()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Amp) {
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            let rhs = self.parse_eq()?;
            lhs = Expr::new(
                ExprKind::Binary(BinaryOp::BitAnd, Box::new(lhs), Box::new(rhs)),
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_rel()?;
        let mut chain = 0usize;
        loop {
            let op = match self.cur().kind {
                TokKind::EqEq => BinaryOp::Eq,
                TokKind::Ne => BinaryOp::Ne,
                _ => break,
            };
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            self.pos += 1;
            let rhs = self.parse_rel()?;
            lhs = Expr::new(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_shift()?;
        let mut chain = 0usize;
        loop {
            let op = match self.cur().kind {
                TokKind::Lt => BinaryOp::Lt,
                TokKind::Le => BinaryOp::Le,
                TokKind::Gt => BinaryOp::Gt,
                TokKind::Ge => BinaryOp::Ge,
                _ => break,
            };
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            self.pos += 1;
            let rhs = self.parse_shift()?;
            lhs = Expr::new(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_add()?;
        let mut chain = 0usize;
        loop {
            let op = match self.cur().kind {
                TokKind::Shl => BinaryOp::Shl,
                TokKind::Shr => BinaryOp::Shr,
                _ => break,
            };
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            self.pos += 1;
            let rhs = self.parse_add()?;
            lhs = Expr::new(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_mul()?;
        let mut chain = 0usize;
        loop {
            let op = match self.cur().kind {
                TokKind::Plus => BinaryOp::Add,
                TokKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            self.pos += 1;
            let rhs = self.parse_mul()?;
            lhs = Expr::new(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, HlslCompileError> {
        let mut lhs = self.parse_unary()?;
        let mut chain = 0usize;
        loop {
            let op = match self.cur().kind {
                TokKind::Star => BinaryOp::Mul,
                TokKind::Slash => BinaryOp::Div,
                TokKind::Percent => BinaryOp::Rem,
                _ => break,
            };
            chain += 1;
            if chain > MAX_CHAIN_DEPTH {
                return Err(self.err(
                    lhs.span,
                    "X3000",
                    format!("HLSL expression chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                ));
            }
            let span = lhs.span;
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = Expr::new(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn try_parse_cast(&mut self) -> Result<Option<Expr>, HlslCompileError> {
        if !matches!(self.cur().kind, TokKind::LParen) {
            return Ok(None);
        }
        let saved = self.pos;
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            self.pos += 1;
            let mut is_type = false;
            if let TokKind::Ident(s) = &self.cur().kind {
                if matches!(s.as_str(), "row_major" | "column_major" | "const")
                    || self.is_type_keyword(s)
                    || (matches!(s.as_str(), "vector" | "matrix")
                        && matches!(self.peek_at(1).kind, TokKind::Lt))
                {
                    is_type = true;
                }
            }
            if !is_type {
                self.pos = saved;
                return Ok(None);
            }
            if let Ok(base_ty) = self.parse_type() {
                let mut dims = Vec::new();
                let mut dims_ok = true;
                while matches!(self.cur().kind, TokKind::LBracket) {
                    if let Ok(Some(len)) = self.parse_optional_array_dim() {
                        dims.push(len);
                    } else {
                        dims_ok = false;
                        break;
                    }
                }
                if dims_ok && self.eat(&TokKind::RParen) {
                    let ty = Self::wrap_array_dims(base_ty, &dims);
                    if matches!(self.cur().kind, TokKind::LBrace) {
                        let expr = self.parse_init_list()?;
                        let cast = Expr::new(ExprKind::Cast(ty, Box::new(expr)), span);
                        return self.parse_postfix_from(cast).map(Some);
                    }
                    let expr = self.parse_unary()?;
                    return Ok(Some(Expr::new(ExprKind::Cast(ty, Box::new(expr)), span)));
                }
            }
            self.pos = saved;
            Ok(None)
        })();
        self.leave_depth();
        res
    }

    fn parse_unary(&mut self) -> Result<Expr, HlslCompileError> {
        if let Some(cast) = self.try_parse_cast()? {
            return Ok(cast);
        }
        let span = self.cur().span;
        let op = match self.cur().kind {
            TokKind::Minus => Some(UnaryOp::Neg),
            TokKind::Plus => Some(UnaryOp::Pos),
            TokKind::Bang => Some(UnaryOp::LogNot),
            TokKind::Tilde => Some(UnaryOp::BitNot),
            TokKind::PlusPlus => Some(UnaryOp::PreInc),
            TokKind::MinusMinus => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = op {
            self.enter_depth(span)?;
            self.pos += 1;
            let res = self.parse_unary();
            self.leave_depth();
            let inner = res?;
            return Ok(Expr::new(ExprKind::Unary(op, Box::new(inner)), span));
        }
        self.parse_postfix()
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, HlslCompileError> {
        let span = self.cur().span;
        self.enter_depth(span)?;
        let res = (|| {
            self.expect(&TokKind::LParen, "`(`")?;
            let mut args = Vec::new();
            if !matches!(self.cur().kind, TokKind::RParen) {
                loop {
                    args.push(self.parse_var_init_expr()?);
                    if !self.eat(&TokKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RParen, "`)`")?;
            Ok(args)
        })();
        self.leave_depth();
        res
    }

    fn parse_postfix(&mut self) -> Result<Expr, HlslCompileError> {
        let expr = self.parse_primary()?;
        self.parse_postfix_from(expr)
    }

    fn parse_postfix_from(&mut self, mut expr: Expr) -> Result<Expr, HlslCompileError> {
        let mut chain = 0usize;
        loop {
            let span = self.cur().span;
            if self.eat(&TokKind::Dot) {
                chain += 1;
                if chain > MAX_CHAIN_DEPTH {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("HLSL postfix chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                    ));
                }
                let (member, _) = self.expect_ident("member or method name")?;
                if matches!(self.cur().kind, TokKind::LParen) {
                    let args = self.parse_arg_list()?;
                    expr = Expr::new(ExprKind::MethodCall(Box::new(expr), member, args), span);
                } else if matches!(self.cur().kind, TokKind::Lt) {
                    let saved = self.pos;
                    self.pos += 1;
                    let parsed_ty = self.parse_type().ok();
                    if let Some(ty_arg) = parsed_ty {
                        if self.eat(&TokKind::Gt) && matches!(self.cur().kind, TokKind::LParen) {
                            let args = self.parse_arg_list()?;
                            expr = Expr::new(
                                ExprKind::TemplatedMethodCall(Box::new(expr), member, ty_arg, args),
                                span,
                            );
                            continue;
                        }
                    }
                    self.pos = saved;
                    expr = Expr::new(ExprKind::Member(Box::new(expr), member), span);
                } else {
                    expr = Expr::new(ExprKind::Member(Box::new(expr), member), span);
                }
            } else if self.eat(&TokKind::LBracket) {
                chain += 1;
                if chain > MAX_CHAIN_DEPTH {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("HLSL postfix chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                    ));
                }
                let idx = self.parse_expr()?;
                self.expect(&TokKind::RBracket, "`]`")?;
                expr = Expr::new(ExprKind::Index(Box::new(expr), Box::new(idx)), span);
            } else if self.eat(&TokKind::PlusPlus) {
                chain += 1;
                if chain > MAX_CHAIN_DEPTH {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("HLSL postfix chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                    ));
                }
                expr = Expr::new(ExprKind::Unary(UnaryOp::PostInc, Box::new(expr)), span);
            } else if self.eat(&TokKind::MinusMinus) {
                chain += 1;
                if chain > MAX_CHAIN_DEPTH {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("HLSL postfix chain exceeds maximum length ({MAX_CHAIN_DEPTH})"),
                    ));
                }
                expr = Expr::new(ExprKind::Unary(UnaryOp::PostDec, Box::new(expr)), span);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, HlslCompileError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokKind::FloatLit(v) => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::FloatLit(v), tok.span))
            }
            TokKind::IntLit(v) => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::IntLit(v), tok.span))
            }
            TokKind::UintLit(v) => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::UintLit(v), tok.span))
            }
            TokKind::Int64Lit(v) => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::Int64Lit(v), tok.span))
            }
            TokKind::Uint64Lit(v) => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::Uint64Lit(v), tok.span))
            }
            TokKind::Ident(ref s) if s == "true" => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::BoolLit(true), tok.span))
            }
            TokKind::Ident(ref s) if s == "false" => {
                self.pos += 1;
                Ok(Expr::new(ExprKind::BoolLit(false), tok.span))
            }
            TokKind::Ident(s) => {
                if matches!(s.as_str(), "vector" | "matrix")
                    && matches!(self.peek_at(1).kind, TokKind::Lt)
                {
                    let saved = self.pos;
                    if let Ok(ty) = self.parse_type() {
                        if matches!(self.cur().kind, TokKind::LParen) {
                            let args = self.parse_arg_list()?;
                            return Ok(Expr::new(ExprKind::Construct(ty, args), tok.span));
                        }
                    }
                    self.pos = saved;
                }
                if let Some(ty) =
                    parse_builtin_type_name(&s).or_else(|| self.typedefs.get(&s).cloned())
                {
                    if matches!(self.peek_at(1).kind, TokKind::LParen) {
                        self.pos += 1;
                        let args = self.parse_arg_list()?;
                        return Ok(Expr::new(ExprKind::Construct(ty, args), tok.span));
                    }
                }
                self.pos += 1;
                if matches!(self.cur().kind, TokKind::LParen) {
                    let args = self.parse_arg_list()?;
                    Ok(Expr::new(ExprKind::Call(s, args), tok.span))
                } else {
                    Ok(Expr::new(ExprKind::Ident(s), tok.span))
                }
            }
            TokKind::LParen => {
                self.pos += 1;
                let e = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                Ok(e)
            }
            other => Err(self.err(
                tok.span,
                "X3000",
                format!("unexpected token `{other:?}` in expression"),
            )),
        }
    }
}

pub(crate) fn eval_const_i64(expr: &Expr) -> Option<i64> {
    let empty = BTreeMap::new();
    eval_const_i64_with(expr, &empty)
}

pub(crate) fn eval_const_i64_with(expr: &Expr, const_ints: &BTreeMap<String, i64>) -> Option<i64> {
    eval_const_i64_depth(expr, const_ints, 0)
}

fn eval_const_i64_depth(
    expr: &Expr,
    const_ints: &BTreeMap<String, i64>,
    depth: usize,
) -> Option<i64> {
    if depth >= MAX_CONST_EVAL_DEPTH {
        return None;
    }
    match &expr.kind {
        ExprKind::IntLit(v) | ExprKind::Int64Lit(v) => Some(*v),
        ExprKind::UintLit(v) | ExprKind::Uint64Lit(v) => Some(*v as i64),
        ExprKind::BoolLit(b) => Some(i64::from(*b)),
        ExprKind::Ident(name) => const_ints.get(name).copied(),
        ExprKind::Cast(_, inner) => eval_const_i64_depth(inner, const_ints, depth + 1),
        ExprKind::Comma(exprs) => exprs
            .last()
            .and_then(|e| eval_const_i64_depth(e, const_ints, depth + 1)),
        ExprKind::Unary(UnaryOp::Neg, a) => {
            eval_const_i64_depth(a, const_ints, depth + 1)?.checked_neg()
        }
        ExprKind::Unary(UnaryOp::Pos, a) => eval_const_i64_depth(a, const_ints, depth + 1),
        ExprKind::Unary(UnaryOp::BitNot, a) => {
            Some(!eval_const_i64_depth(a, const_ints, depth + 1)?)
        }
        ExprKind::Binary(op, a, b) => {
            let l = eval_const_i64_depth(a, const_ints, depth + 1)?;
            let r = eval_const_i64_depth(b, const_ints, depth + 1)?;
            match op {
                BinaryOp::Add => Some(l.wrapping_add(r)),
                BinaryOp::Sub => Some(l.wrapping_sub(r)),
                BinaryOp::Mul => Some(l.wrapping_mul(r)),
                BinaryOp::Div if r != 0 => Some(l.wrapping_div(r)),
                BinaryOp::Rem if r != 0 => Some(l.wrapping_rem(r)),
                BinaryOp::Shl => Some(l.wrapping_shl((r as u32) & 63)),
                BinaryOp::Shr => Some(l.wrapping_shr((r as u32) & 63)),
                BinaryOp::BitOr => Some(l | r),
                BinaryOp::BitAnd => Some(l & r),
                BinaryOp::BitXor => Some(l ^ r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn collect_struct_refs_from_ty<'a>(ty: &'a Ty, out: &mut Vec<&'a str>) {
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        match cur {
            Ty::Struct(name) => out.push(name.as_str()),
            Ty::Array(inner, _)
            | Ty::PointStream(inner)
            | Ty::LineStream(inner)
            | Ty::TriangleStream(inner)
            | Ty::InputPatch(inner, _)
            | Ty::OutputPatch(inner, _) => stack.push(inner.as_ref()),
            _ => {}
        }
    }
}

fn validate_no_cyclic_structs(
    decls: &[TopDecl],
    source_name: &str,
) -> Result<(), HlslCompileError> {
    let mut struct_map: BTreeMap<&str, (&StructDecl, Vec<&str>)> = BTreeMap::new();
    for d in decls {
        if let TopDecl::Struct(sd) = d {
            let mut deps = Vec::new();
            if let Some(ref parent) = sd.parent {
                deps.push(parent.as_str());
            }
            for f in &sd.fields {
                collect_struct_refs_from_ty(&f.ty, &mut deps);
            }
            struct_map.insert(sd.name.as_str(), (sd, deps));
        }
    }
    // 0 = unvisited, 1 = visiting (on active stack), 2 = done
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    for (&start, &(sd, _)) in &struct_map {
        if color.get(start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(&str, usize)> = vec![(start, 0)];
        color.insert(start, 1);
        while let Some((node, edge_idx)) = stack.last_mut() {
            let node_name = *node;
            let next_edge = struct_map
                .get(node_name)
                .and_then(|(_, deps)| deps.get(*edge_idx).copied());
            if let Some(dep) = next_edge {
                *edge_idx += 1;
                if !struct_map.contains_key(dep) {
                    continue;
                }
                match color.get(dep).copied().unwrap_or(0) {
                    1 => {
                        return Err(HlslCompileError::new(
                            source_name,
                            sd.span.line,
                            sd.span.col,
                            "X3000",
                            format!("cyclic struct definition involving `{dep}`"),
                        ));
                    }
                    0 => {
                        color.insert(dep, 1);
                        stack.push((dep, 0));
                    }
                    _ => {}
                }
            } else {
                color.insert(node_name, 2);
                stack.pop();
            }
        }
    }
    Ok(())
}

pub(crate) fn parse_hlsl(
    src: &str,
    source_name: &str,
    default_row_major: bool,
) -> Result<TranslationUnit, HlslCompileError> {
    let toks = tokenize(src, source_name)?;
    // Pre-scan top-level `struct <Ident>` names so forward-referenced structs
    // inside `StructuredBuffer<T>`, `ConstantBuffer<T>`, and nested structs parse cleanly.
    let mut struct_names = BTreeSet::new();
    struct_names.insert("RayDesc".to_owned());
    struct_names.insert("BuiltInTriangleIntersectionAttributes".to_owned());
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i].kind {
            TokKind::LBrace => brace_depth += 1,
            TokKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            TokKind::Ident(s) if brace_depth == 0 && s == "struct" => {
                if let Some(TokKind::Ident(sname)) = toks.get(i + 1).map(|t| &t.kind) {
                    if matches!(
                        toks.get(i + 2).map(|t| &t.kind),
                        Some(TokKind::LBrace | TokKind::Semi)
                    ) {
                        struct_names.insert(sname.clone());
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    let mut p = Parser {
        source_name,
        toks,
        pos: 0,
        struct_names,
        typedefs: BTreeMap::new(),
        const_ints: BTreeMap::new(),
        default_row_major,
        depth: 0,
    };
    p.parse_translation_unit()
}
