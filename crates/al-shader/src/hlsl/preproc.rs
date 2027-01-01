//! HLSL C-style preprocessor handling `D3D_SHADER_MACRO`, comments, line splicing,
//! `#define`/`#undef` (object-like and function-like), and `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif`.

use super::{HlslCompileError, HlslDefine};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
enum MacroDef {
    Object(String),
    Function { params: Vec<String>, body: String },
}

#[derive(Debug, Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    active: bool,
    any_taken: bool,
    seen_else: bool,
}

fn strip_comments_preserve_lines(src: &str, source_name: &str) -> Result<String, HlslCompileError> {
    // First normalize CRLF / CR -> LF.
    let norm = src.replace("\r\n", "\n").replace('\r', "\n");
    let bytes = norm.as_bytes();
    let mut out = String::with_capacity(norm.len());
    let mut i = 0usize;
    let mut line = 1usize;
    let mut in_string = false;
    let mut in_char = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string || in_char {
            let quote = if in_string { b'"' } else { b'\'' };
            if b == b'\\' && i + 1 < bytes.len() {
                out.push('\\');
                let next = norm[i + 1..].chars().next().unwrap_or('\n');
                out.push(next);
                if next == '\n' {
                    line += 1;
                }
                i += 1 + next.len_utf8();
                continue;
            }
            if b == quote {
                if in_string {
                    in_string = false;
                } else {
                    in_char = false;
                }
            } else if b == b'\n' {
                in_string = false;
                in_char = false;
                line += 1;
            }
            let ch_len = norm[i..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&norm[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_char = true;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\n' {
                    out.push('\n');
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                return Err(HlslCompileError::new(
                    source_name,
                    start_line,
                    1,
                    "X3000",
                    "unterminated block comment",
                ));
            }
            out.push(' ');
            continue;
        }
        if b == b'\n' {
            line += 1;
        }
        let ch_len = norm[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&norm[i..i + ch_len]);
        i += ch_len;
    }
    Ok(out)
}

fn splice_lines(src: &str) -> Vec<String> {
    let raw_lines: Vec<&str> = src.split('\n').collect();
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut i = 0usize;
    while i < raw_lines.len() {
        let mut combined = raw_lines[i].to_owned();
        let mut extra_blank = 0usize;
        while i + 1 < raw_lines.len() {
            let trimmed_len = combined.trim_end_matches([' ', '\t']).len();
            if trimmed_len > 0 && combined.as_bytes()[trimmed_len - 1] == b'\\' {
                combined.truncate(trimmed_len - 1);
                i += 1;
                combined.push_str(raw_lines[i]);
                extra_blank += 1;
            } else {
                break;
            }
        }
        out.push(combined);
        for _ in 0..extra_blank {
            out.push(String::new());
        }
        i += 1;
    }
    out
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

const MAX_MACRO_EXPANSION_DEPTH: usize = 32;
const MAX_MACRO_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_PP_EXPR_DEPTH: usize = 64;
const MAX_PP_SOURCE_BYTES: usize = 8 * 1024 * 1024;
const MAX_PP_COND_DEPTH: usize = 128;
const MAX_PP_MACROS: usize = 4_096;

#[inline]
fn advance_escaped_char(text: &str, i: usize) -> usize {
    let next_len = text[i + 1..].chars().next().map_or(0, char::len_utf8);
    i + 1 + next_len
}

fn expand_macros(
    text: &str,
    macros: &BTreeMap<String, MacroDef>,
    disabled: &BTreeSet<String>,
    handle_defined: bool,
) -> Result<String, &'static str> {
    let mut budget = MAX_MACRO_OUTPUT_BYTES;
    expand_macros_inner(text, macros, disabled, handle_defined, 0, &mut budget)
}

fn expand_macros_inner(
    text: &str,
    macros: &BTreeMap<String, MacroDef>,
    disabled: &BTreeSet<String>,
    handle_defined: bool,
    depth: usize,
    budget: &mut usize,
) -> Result<String, &'static str> {
    if depth > MAX_MACRO_EXPANSION_DEPTH {
        return Err("macro expansion nesting depth exceeded safety limit");
    }
    if text.len() > *budget {
        return Err("macro expansion output exceeded safety limit");
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len().min(MAX_MACRO_OUTPUT_BYTES));
    let mut i = 0usize;
    let push_str_checked =
        |out: &mut String, s: &str, budget: &mut usize| -> Result<(), &'static str> {
            if s.len() > *budget {
                return Err("macro expansion output exceeded safety limit");
            }
            *budget -= s.len();
            out.push_str(s);
            Ok(())
        };
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i = advance_escaped_char(text, i);
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += text[i..].chars().next().map_or(1, char::len_utf8);
            }
            push_str_checked(&mut out, &text[start..i], budget)?;
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &text[start..i];
            if handle_defined && ident == "defined" {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let has_paren = j < bytes.len() && bytes[j] == b'(';
                if has_paren {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                }
                if j < bytes.len() && is_ident_start(bytes[j]) {
                    let ns = j;
                    j += 1;
                    while j < bytes.len() && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    let target = &text[ns..j];
                    if has_paren {
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b')' {
                            j += 1;
                        }
                    }
                    out.push(if macros.contains_key(target) {
                        '1'
                    } else {
                        '0'
                    });
                    i = j;
                    continue;
                }
            }

            if !disabled.contains(ident) {
                if let Some(def) = macros.get(ident) {
                    match def {
                        MacroDef::Object(body) => {
                            let mut next_disabled = disabled.clone();
                            next_disabled.insert(ident.to_owned());
                            let expanded = expand_macros_inner(
                                body,
                                macros,
                                &next_disabled,
                                handle_defined,
                                depth + 1,
                                budget,
                            )?;
                            push_str_checked(&mut out, &expanded, budget)?;
                            continue;
                        }
                        MacroDef::Function { params, body } => {
                            let mut j = i;
                            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                                j += 1;
                            }
                            if j < bytes.len() && bytes[j] == b'(' {
                                if let Some((args, after_paren)) =
                                    parse_macro_call_args(text, j + 1)
                                {
                                    // Spec: C99 §6.10.3.1 / HLSL — macro-expand each argument
                                    // before substitution without disabling the outer macro, so
                                    // nested calls like `MAX(a, MAX(b, c))` expand cleanly.
                                    let mut expanded_args = Vec::with_capacity(args.len());
                                    for a in &args {
                                        expanded_args.push(expand_macros_inner(
                                            a,
                                            macros,
                                            disabled,
                                            handle_defined,
                                            depth + 1,
                                            budget,
                                        )?);
                                    }
                                    let substituted = substitute_fn_macro(
                                        params,
                                        body,
                                        &args,
                                        &expanded_args,
                                        *budget,
                                    )?;
                                    let mut next_disabled = disabled.clone();
                                    next_disabled.insert(ident.to_owned());
                                    let expanded = expand_macros_inner(
                                        &substituted,
                                        macros,
                                        &next_disabled,
                                        handle_defined,
                                        depth + 1,
                                        budget,
                                    )?;
                                    push_str_checked(&mut out, &expanded, budget)?;
                                    i = after_paren;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            push_str_checked(&mut out, ident, budget)?;
            continue;
        }
        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        if ch_len > *budget {
            return Err("macro expansion output exceeded safety limit");
        }
        *budget -= ch_len;
        out.push_str(&text[i..i + ch_len]);
        i += ch_len;
    }
    Ok(out)
}

fn parse_macro_call_args(text: &str, start: usize) -> Option<(Vec<String>, usize)> {
    let bytes = text.as_bytes();
    let mut args = Vec::new();
    let mut cur_start = start;
    let mut depth = 1usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i = advance_escaped_char(text, i);
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += text[i..].chars().next().map_or(1, char::len_utf8);
                }
                continue;
            }
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    let arg = text[cur_start..i].trim().to_owned();
                    if !(args.is_empty() && arg.is_empty()) {
                        args.push(arg);
                    }
                    return Some((args, i + 1));
                }
            }
            b',' if depth == 1 => {
                args.push(text[cur_start..i].trim().to_owned());
                cur_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn substitute_fn_macro(
    params: &[String],
    body: &str,
    raw_args: &[String],
    expanded_args: &[String],
    max_bytes: usize,
) -> Result<String, &'static str> {
    let mut raw_map = BTreeMap::new();
    let mut exp_map = BTreeMap::new();
    for (idx, name) in params.iter().enumerate() {
        let rval = raw_args.get(idx).map(String::as_str).unwrap_or("");
        let eval = expanded_args.get(idx).map(String::as_str).unwrap_or("");
        raw_map.insert(name.as_str(), rval);
        exp_map.insert(name.as_str(), eval);
    }

    // Tokenize body into alternating chunks preserving whitespace/punctuation so `##`
    // can paste adjacent operands (using raw unexpanded args per C99 6.10.3.3) and
    // `#param` stringizes raw args.
    #[derive(Clone)]
    struct Seg {
        text: String,
        is_ws: bool,
        is_hash_hash: bool,
        is_hash: bool,
        is_ident: bool,
    }
    let bytes = body.as_bytes();
    let mut segs: Vec<Seg> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            segs.push(Seg {
                text: body[start..i].to_owned(),
                is_ws: true,
                is_hash_hash: false,
                is_hash: false,
                is_ident: false,
            });
            continue;
        }
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i = advance_escaped_char(body, i);
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += body[i..].chars().next().map_or(1, char::len_utf8);
            }
            segs.push(Seg {
                text: body[start..i].to_owned(),
                is_ws: false,
                is_hash_hash: false,
                is_hash: false,
                is_ident: false,
            });
            continue;
        }
        if b == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'#' {
            segs.push(Seg {
                text: "##".to_owned(),
                is_ws: false,
                is_hash_hash: true,
                is_hash: false,
                is_ident: false,
            });
            i += 2;
            continue;
        }
        if b == b'#' {
            segs.push(Seg {
                text: "#".to_owned(),
                is_ws: false,
                is_hash_hash: false,
                is_hash: true,
                is_ident: false,
            });
            i += 1;
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            segs.push(Seg {
                text: body[start..i].to_owned(),
                is_ws: false,
                is_hash_hash: false,
                is_hash: false,
                is_ident: true,
            });
            continue;
        }
        let start = i;
        let ch_len = body[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
        segs.push(Seg {
            text: body[start..i].to_owned(),
            is_ws: false,
            is_hash_hash: false,
            is_hash: false,
            is_ident: false,
        });
    }

    let push_checked = |out: &mut String, s: &str| -> Result<(), &'static str> {
        if out.len().saturating_add(s.len()) > max_bytes {
            return Err("macro expansion output exceeded safety limit");
        }
        out.push_str(s);
        Ok(())
    };

    let has_hash_hash = segs.iter().any(|s| s.is_hash_hash);
    let mut out = String::with_capacity(body.len().min(max_bytes));
    if !has_hash_hash && !segs.iter().any(|s| s.is_hash) {
        for seg in &segs {
            let chunk = if seg.is_ident {
                exp_map
                    .get(seg.text.as_str())
                    .copied()
                    .unwrap_or(seg.text.as_str())
            } else {
                seg.text.as_str()
            };
            push_checked(&mut out, chunk)?;
        }
        return Ok(out);
    }

    let next_non_ws = |from: usize| -> Option<usize> {
        let mut k = from;
        while k < segs.len() {
            if !segs[k].is_ws {
                return Some(k);
            }
            k += 1;
        }
        None
    };

    let mut idx = 0usize;
    let mut pending_ws = String::new();
    let mut prev_emitted_pasted = false;
    while idx < segs.len() {
        let seg = &segs[idx];
        if seg.is_ws {
            if prev_emitted_pasted {
                // Hold whitespace until we see whether `##` follows.
                pending_ws.push_str(&seg.text);
            } else if next_non_ws(idx + 1).is_some_and(|n| segs[n].is_hash_hash) {
                // Drop whitespace immediately before `##`.
            } else {
                push_checked(&mut out, &seg.text)?;
            }
            idx += 1;
            continue;
        }
        if seg.is_hash_hash {
            pending_ws.clear();
            let rhs_idx = next_non_ws(idx + 1);
            if let Some(ri) = rhs_idx {
                let rseg = &segs[ri];
                let rchunk = if rseg.is_ident {
                    raw_map
                        .get(rseg.text.as_str())
                        .copied()
                        .unwrap_or(rseg.text.as_str())
                } else {
                    rseg.text.as_str()
                };
                push_checked(&mut out, rchunk)?;
                idx = ri + 1;
                prev_emitted_pasted = true;
            } else {
                idx += 1;
                prev_emitted_pasted = false;
            }
            continue;
        }
        if !pending_ws.is_empty() {
            push_checked(&mut out, &pending_ws)?;
            pending_ws.clear();
        }
        prev_emitted_pasted = false;
        if seg.is_hash {
            if let Some(ri) = next_non_ws(idx + 1) {
                let rseg = &segs[ri];
                if rseg.is_ident {
                    if let Some(&rval) = raw_map.get(rseg.text.as_str()) {
                        push_checked(&mut out, "\"")?;
                        for ch in rval.chars() {
                            match ch {
                                '\\' => push_checked(&mut out, "\\\\")?,
                                '"' => push_checked(&mut out, "\\\"")?,
                                _ => {
                                    let mut buf = [0u8; 4];
                                    push_checked(&mut out, ch.encode_utf8(&mut buf))?;
                                }
                            }
                        }
                        push_checked(&mut out, "\"")?;
                        idx = ri + 1;
                        continue;
                    }
                }
            }
            push_checked(&mut out, "#")?;
            idx += 1;
            continue;
        }
        if seg.is_ident {
            let adj_paste = next_non_ws(idx + 1).is_some_and(|n| segs[n].is_hash_hash);
            let chunk = if adj_paste {
                raw_map
                    .get(seg.text.as_str())
                    .copied()
                    .unwrap_or(seg.text.as_str())
            } else {
                exp_map
                    .get(seg.text.as_str())
                    .copied()
                    .unwrap_or(seg.text.as_str())
            };
            push_checked(&mut out, chunk)?;
            prev_emitted_pasted = adj_paste;
        } else {
            push_checked(&mut out, &seg.text)?;
        }
        idx += 1;
    }
    if !pending_ws.is_empty() {
        push_checked(&mut out, &pending_ws)?;
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PpTok {
    Num(i64),
    Ident(String),
    Op(&'static str),
    LParen,
    RParen,
    Question,
    Colon,
}

fn tokenize_pp_expr(s: &str) -> Vec<PpTok> {
    let b = s.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i].is_ascii_digit() {
            let start = i;
            if b[i] == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                while i < b.len() && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = u64::from_str_radix(&s[start + 2..i], 16).unwrap_or(0) as i64;
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                toks.push(PpTok::Num(val));
            } else if b[i] == b'0' && i + 1 < b.len() && (b[i + 1] == b'b' || b[i + 1] == b'B') {
                i += 2;
                while i < b.len() && matches!(b[i], b'0' | b'1') {
                    i += 1;
                }
                let val = u64::from_str_radix(&s[start + 2..i], 2).unwrap_or(0) as i64;
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                toks.push(PpTok::Num(val));
            } else {
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                let val = s[start..i].parse::<i64>().unwrap_or(0);
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                toks.push(PpTok::Num(val));
            }
            continue;
        }
        if is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            toks.push(PpTok::Ident(s[start..i].to_owned()));
            continue;
        }
        let two = s.get(i..i + 2);
        if let Some(op) = match two {
            Some("||") => Some("||"),
            Some("&&") => Some("&&"),
            Some("==") => Some("=="),
            Some("!=") => Some("!="),
            Some("<=") => Some("<="),
            Some(">=") => Some(">="),
            Some("<<") => Some("<<"),
            Some(">>") => Some(">>"),
            _ => None,
        } {
            toks.push(PpTok::Op(op));
            i += 2;
            continue;
        }
        match b[i] {
            b'(' => toks.push(PpTok::LParen),
            b')' => toks.push(PpTok::RParen),
            b'?' => toks.push(PpTok::Question),
            b':' => toks.push(PpTok::Colon),
            b'!' => toks.push(PpTok::Op("!")),
            b'~' => toks.push(PpTok::Op("~")),
            b'+' => toks.push(PpTok::Op("+")),
            b'-' => toks.push(PpTok::Op("-")),
            b'*' => toks.push(PpTok::Op("*")),
            b'/' => toks.push(PpTok::Op("/")),
            b'%' => toks.push(PpTok::Op("%")),
            b'<' => toks.push(PpTok::Op("<")),
            b'>' => toks.push(PpTok::Op(">")),
            b'&' => toks.push(PpTok::Op("&")),
            b'^' => toks.push(PpTok::Op("^")),
            b'|' => toks.push(PpTok::Op("|")),
            _ => {}
        }
        i += 1;
    }
    toks
}

struct PpExprParser<'a> {
    toks: &'a [PpTok],
    pos: usize,
    depth: usize,
}

impl<'a> PpExprParser<'a> {
    fn peek(&self) -> Option<&PpTok> {
        self.toks.get(self.pos)
    }

    fn eval_ternary(&mut self) -> i64 {
        if self.depth >= MAX_PP_EXPR_DEPTH {
            return 0;
        }
        self.depth += 1;
        let cond = self.eval_or();
        let res = if self.peek() == Some(&PpTok::Question) {
            self.pos += 1;
            let t = self.eval_ternary();
            if self.peek() == Some(&PpTok::Colon) {
                self.pos += 1;
            }
            let f = self.eval_ternary();
            if cond != 0 {
                t
            } else {
                f
            }
        } else {
            cond
        };
        self.depth -= 1;
        res
    }

    fn eval_or(&mut self) -> i64 {
        let mut v = self.eval_and();
        while self.peek() == Some(&PpTok::Op("||")) {
            self.pos += 1;
            let r = self.eval_and();
            v = i64::from(v != 0 || r != 0);
        }
        v
    }

    fn eval_and(&mut self) -> i64 {
        let mut v = self.eval_bitor();
        while self.peek() == Some(&PpTok::Op("&&")) {
            self.pos += 1;
            let r = self.eval_bitor();
            v = i64::from(v != 0 && r != 0);
        }
        v
    }

    fn eval_bitor(&mut self) -> i64 {
        let mut v = self.eval_bitxor();
        while self.peek() == Some(&PpTok::Op("|")) {
            self.pos += 1;
            v |= self.eval_bitxor();
        }
        v
    }

    fn eval_bitxor(&mut self) -> i64 {
        let mut v = self.eval_bitand();
        while self.peek() == Some(&PpTok::Op("^")) {
            self.pos += 1;
            v ^= self.eval_bitand();
        }
        v
    }

    fn eval_bitand(&mut self) -> i64 {
        let mut v = self.eval_eq();
        while self.peek() == Some(&PpTok::Op("&")) {
            self.pos += 1;
            v &= self.eval_eq();
        }
        v
    }

    fn eval_eq(&mut self) -> i64 {
        let mut v = self.eval_rel();
        loop {
            match self.peek() {
                Some(&PpTok::Op("==")) => {
                    self.pos += 1;
                    v = i64::from(v == self.eval_rel());
                }
                Some(&PpTok::Op("!=")) => {
                    self.pos += 1;
                    v = i64::from(v != self.eval_rel());
                }
                _ => break,
            }
        }
        v
    }

    fn eval_rel(&mut self) -> i64 {
        let mut v = self.eval_shift();
        loop {
            match self.peek() {
                Some(&PpTok::Op("<")) => {
                    self.pos += 1;
                    v = i64::from(v < self.eval_shift());
                }
                Some(&PpTok::Op("<=")) => {
                    self.pos += 1;
                    v = i64::from(v <= self.eval_shift());
                }
                Some(&PpTok::Op(">")) => {
                    self.pos += 1;
                    v = i64::from(v > self.eval_shift());
                }
                Some(&PpTok::Op(">=")) => {
                    self.pos += 1;
                    v = i64::from(v >= self.eval_shift());
                }
                _ => break,
            }
        }
        v
    }

    fn eval_shift(&mut self) -> i64 {
        let mut v = self.eval_add();
        loop {
            match self.peek() {
                Some(&PpTok::Op("<<")) => {
                    self.pos += 1;
                    let r = self.eval_add();
                    v = v.wrapping_shl((r as u32) & 63);
                }
                Some(&PpTok::Op(">>")) => {
                    self.pos += 1;
                    let r = self.eval_add();
                    v = v.wrapping_shr((r as u32) & 63);
                }
                _ => break,
            }
        }
        v
    }

    fn eval_add(&mut self) -> i64 {
        let mut v = self.eval_mul();
        loop {
            match self.peek() {
                Some(&PpTok::Op("+")) => {
                    self.pos += 1;
                    v = v.wrapping_add(self.eval_mul());
                }
                Some(&PpTok::Op("-")) => {
                    self.pos += 1;
                    v = v.wrapping_sub(self.eval_mul());
                }
                _ => break,
            }
        }
        v
    }

    fn eval_mul(&mut self) -> i64 {
        let mut v = self.eval_unary();
        loop {
            match self.peek() {
                Some(&PpTok::Op("*")) => {
                    self.pos += 1;
                    v = v.wrapping_mul(self.eval_unary());
                }
                Some(&PpTok::Op("/")) => {
                    self.pos += 1;
                    let r = self.eval_unary();
                    v = if r == 0 { 0 } else { v.wrapping_div(r) };
                }
                Some(&PpTok::Op("%")) => {
                    self.pos += 1;
                    let r = self.eval_unary();
                    v = if r == 0 { 0 } else { v.wrapping_rem(r) };
                }
                _ => break,
            }
        }
        v
    }

    fn eval_unary(&mut self) -> i64 {
        if self.depth >= MAX_PP_EXPR_DEPTH {
            return 0;
        }
        self.depth += 1;
        let res = match self.peek() {
            Some(&PpTok::Op("!")) => {
                self.pos += 1;
                i64::from(self.eval_unary() == 0)
            }
            Some(&PpTok::Op("~")) => {
                self.pos += 1;
                !self.eval_unary()
            }
            Some(&PpTok::Op("-")) => {
                self.pos += 1;
                self.eval_unary().wrapping_neg()
            }
            Some(&PpTok::Op("+")) => {
                self.pos += 1;
                self.eval_unary()
            }
            _ => self.eval_primary(),
        };
        self.depth -= 1;
        res
    }

    fn eval_primary(&mut self) -> i64 {
        match self.peek().cloned() {
            Some(PpTok::Num(n)) => {
                self.pos += 1;
                n
            }
            Some(PpTok::Ident(id)) => {
                self.pos += 1;
                if id == "true" {
                    1
                } else {
                    0
                }
            }
            Some(PpTok::LParen) => {
                self.pos += 1;
                let v = self.eval_ternary();
                if self.peek() == Some(&PpTok::RParen) {
                    self.pos += 1;
                }
                v
            }
            _ => 0,
        }
    }
}

fn eval_pp_if_expr(expr: &str, macros: &BTreeMap<String, MacroDef>) -> Result<bool, &'static str> {
    let expanded = expand_macros(expr, macros, &BTreeSet::new(), true)?;
    let toks = tokenize_pp_expr(&expanded);
    let mut p = PpExprParser {
        toks: &toks,
        pos: 0,
        depth: 0,
    };
    Ok(p.eval_ternary() != 0)
}

fn parse_define_directive(rest: &str) -> Option<(String, MacroDef)> {
    let trimmed = rest.trim_start();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() || !is_ident_start(bytes[0]) {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len() && is_ident_cont(bytes[i]) {
        i += 1;
    }
    let name = trimmed[..i].to_owned();
    if i < bytes.len() && bytes[i] == b'(' {
        if let Some(close_rel) = trimmed[i + 1..].find(')') {
            let params_str = &trimmed[i + 1..i + 1 + close_rel];
            let params: Vec<String> = params_str
                .split(',')
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            let body = trimmed[i + 1 + close_rel + 1..].trim().to_owned();
            return Some((name, MacroDef::Function { params, body }));
        }
    }
    let body = trimmed[i..].trim().to_owned();
    Some((name, MacroDef::Object(body)))
}

fn has_unclosed_fn_macro_call(text: &str, macros: &BTreeMap<String, MacroDef>) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i = advance_escaped_char(text, i);
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += text[i..].chars().next().map_or(1, char::len_utf8);
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &text[start..i];
            if matches!(macros.get(ident), Some(MacroDef::Function { .. })) {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len()
                    && bytes[j] == b'('
                    && parse_macro_call_args(text, j + 1).is_none()
                {
                    return true;
                }
            }
            continue;
        }
        i += 1;
    }
    false
}

pub(crate) fn preprocess(
    source: &str,
    source_name: &str,
    defines: &[HlslDefine],
) -> Result<String, HlslCompileError> {
    if source.len() > MAX_PP_SOURCE_BYTES {
        return Err(HlslCompileError::new(
            source_name,
            1,
            1,
            "X3000",
            format!("HLSL source exceeds maximum size ({MAX_PP_SOURCE_BYTES} bytes)"),
        ));
    }
    let stripped = strip_comments_preserve_lines(source, source_name)?;
    let lines = splice_lines(&stripped);

    let mut macros: BTreeMap<String, MacroDef> = BTreeMap::new();
    for d in defines {
        let name = d.name.trim();
        if !name.is_empty() {
            // Spec: d3dcommon.h `D3D_SHADER_MACRO` — empty/NULL Definition defines an empty
            // replacement list (equivalent to `#define NAME`), NOT `"1"`.
            macros.insert(name.to_owned(), MacroDef::Object(d.value.clone()));
        }
    }

    let mut cond_stack: Vec<CondFrame> = Vec::new();
    let mut out = String::with_capacity(stripped.len());
    let mut diag_file: String = source_name.to_owned();
    let mut diag_line_offset: i64 = 0;

    let mut idx = 0usize;
    while idx < lines.len() {
        let line_str = &lines[idx];
        let line_no = ((idx as i64 + 1).saturating_add(diag_line_offset)).max(1) as usize;
        let parent_active = cond_stack.last().map_or(true, |f| f.active);
        let trimmed = line_str.trim_start();
        if let Some(after_hash) = trimmed.strip_prefix('#') {
            let dir_trimmed = after_hash.trim_start();
            let kw_end = dir_trimmed
                .bytes()
                .position(|b| !is_ident_cont(b))
                .unwrap_or(dir_trimmed.len());
            let (kw, rest) = (&dir_trimmed[..kw_end], &dir_trimmed[kw_end..]);
            match kw {
                "ifdef" => {
                    let sym = rest.split_whitespace().next().unwrap_or("");
                    if sym.is_empty() {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "#ifdef missing identifier",
                        ));
                    }
                    if cond_stack.len() >= MAX_PP_COND_DEPTH {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            format!("preprocessor #if nesting exceeds maximum depth ({MAX_PP_COND_DEPTH})"),
                        ));
                    }
                    let cond = parent_active && macros.contains_key(sym);
                    cond_stack.push(CondFrame {
                        parent_active,
                        active: cond,
                        any_taken: cond,
                        seen_else: false,
                    });
                }
                "ifndef" => {
                    let sym = rest.split_whitespace().next().unwrap_or("");
                    if sym.is_empty() {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "#ifndef missing identifier",
                        ));
                    }
                    if cond_stack.len() >= MAX_PP_COND_DEPTH {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            format!("preprocessor #if nesting exceeds maximum depth ({MAX_PP_COND_DEPTH})"),
                        ));
                    }
                    let cond = parent_active && !macros.contains_key(sym);
                    cond_stack.push(CondFrame {
                        parent_active,
                        active: cond,
                        any_taken: cond,
                        seen_else: false,
                    });
                }
                "if" => {
                    if cond_stack.len() >= MAX_PP_COND_DEPTH {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            format!("preprocessor #if nesting exceeds maximum depth ({MAX_PP_COND_DEPTH})"),
                        ));
                    }
                    let cond = if parent_active {
                        eval_pp_if_expr(rest, &macros).map_err(|msg| {
                            HlslCompileError::new(&diag_file, line_no, 1, "X3000", msg)
                        })?
                    } else {
                        false
                    };
                    cond_stack.push(CondFrame {
                        parent_active,
                        active: cond,
                        any_taken: cond,
                        seen_else: false,
                    });
                }
                "elif" => {
                    let top = cond_stack.last_mut().ok_or_else(|| {
                        HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "#elif without matching #if",
                        )
                    })?;
                    if top.seen_else {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "#elif after #else",
                        ));
                    }
                    let take = if top.parent_active && !top.any_taken {
                        eval_pp_if_expr(rest, &macros).map_err(|msg| {
                            HlslCompileError::new(&diag_file, line_no, 1, "X3000", msg)
                        })?
                    } else {
                        false
                    };
                    top.active = take;
                    top.any_taken |= take;
                }
                "else" => {
                    let top = cond_stack.last_mut().ok_or_else(|| {
                        HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "#else without matching #if",
                        )
                    })?;
                    if top.seen_else {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "duplicate #else",
                        ));
                    }
                    top.seen_else = true;
                    top.active = top.parent_active && !top.any_taken;
                    top.any_taken = true;
                }
                "endif" => {
                    if cond_stack.pop().is_none() {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "unexpected #endif without matching #if",
                        ));
                    }
                }
                "define" if parent_active => {
                    let (name, def) = parse_define_directive(rest).ok_or_else(|| {
                        HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            "invalid #define syntax",
                        )
                    })?;
                    if macros.len() >= MAX_PP_MACROS && !macros.contains_key(&name) {
                        return Err(HlslCompileError::new(
                            &diag_file,
                            line_no,
                            1,
                            "X3000",
                            format!(
                                "preprocessor macro count exceeds maximum limit ({MAX_PP_MACROS})"
                            ),
                        ));
                    }
                    macros.insert(name, def);
                }
                "undef" if parent_active => {
                    if let Some(sym) = rest.split_whitespace().next() {
                        macros.remove(sym);
                    }
                }
                "error" if parent_active => {
                    return Err(HlslCompileError::new(
                        &diag_file,
                        line_no,
                        1,
                        "X3000",
                        format!("#error {}", rest.trim()),
                    ));
                }
                "line" if parent_active => {
                    let mut parts = rest.split_whitespace();
                    if let Some(num_tok) = parts.next() {
                        if let Ok(target_line) = num_tok.parse::<i64>() {
                            let next_physical = (idx as i64).saturating_add(2);
                            diag_line_offset = target_line.saturating_sub(next_physical);
                        }
                    }
                    if let Some(fname_tok) = parts.next() {
                        if let Some(unquoted) = fname_tok
                            .strip_prefix('"')
                            .and_then(|s| s.strip_suffix('"'))
                        {
                            diag_file = unquoted.to_owned();
                        }
                    }
                }
                "pragma" | "line" | "warning" | "" => {}
                "include" if parent_active => {
                    return Err(HlslCompileError::new(
                        &diag_file,
                        line_no,
                        1,
                        "X1507",
                        format!("cannot open source file {}", rest.trim()),
                    ));
                }
                _ if !parent_active => {}
                other => {
                    return Err(HlslCompileError::new(
                        &diag_file,
                        line_no,
                        1,
                        "X3000",
                        format!("unknown preprocessor directive #{other}"),
                    ));
                }
            }
            out.push('\n');
            idx += 1;
            continue;
        }

        if parent_active {
            // Support multi-line function-like macro invocations while preserving line numbers.
            let mut combined = line_str.clone();
            let mut consumed_extra = 0usize;
            while consumed_extra < 64
                && has_unclosed_fn_macro_call(&combined, &macros)
                && idx + consumed_extra + 1 < lines.len()
            {
                let next_line = &lines[idx + consumed_extra + 1];
                if next_line.trim_start().starts_with('#') {
                    break;
                }
                consumed_extra += 1;
                combined.push(' ');
                combined.push_str(next_line);
            }
            let expanded = expand_macros(&combined, &macros, &BTreeSet::new(), false)
                .map_err(|msg| HlslCompileError::new(&diag_file, line_no, 1, "X3000", msg))?;
            out.push_str(&expanded);
            for _ in 0..consumed_extra {
                out.push('\n');
            }
            idx += consumed_extra;
        }
        out.push('\n');
        idx += 1;
    }

    if !cond_stack.is_empty() {
        let eof_line =
            ((lines.len().max(1) as i64).saturating_add(diag_line_offset)).max(1) as usize;
        return Err(HlslCompileError::new(
            &diag_file,
            eof_line,
            1,
            "X3000",
            "unterminated #if/#ifdef conditional block",
        ));
    }

    Ok(out)
}
