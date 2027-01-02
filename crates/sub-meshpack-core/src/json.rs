//! Tiny JSON reader and serializer for glTF 2.0 JSON chunks (`#![no_std]` + `alloc`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Json::Obj(pairs) => pairs.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn set_key(&mut self, key: &str, val: Json) -> bool {
        let Json::Obj(pairs) = self else {
            return false;
        };
        if let Some((_, slot)) = pairs.iter_mut().find(|(k, _)| k == key) {
            *slot = val;
        } else {
            pairs.push((String::from(key), val));
        }
        true
    }

    pub fn remove_key(&mut self, key: &str) -> Option<Json> {
        let Json::Obj(pairs) = self else {
            return None;
        };
        let pos = pairs.iter().position(|(k, _)| k == key)?;
        Some(pairs.remove(pos).1)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_arr_mut(&mut self) -> Option<&mut Vec<Json>> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_obj_mut(&mut self) -> Option<&mut Vec<(String, Json)>> {
        match self {
            Json::Obj(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Num(n) if n.is_finite() && *n >= 0.0 => {
                #[cfg(target_pointer_width = "64")]
                let in_range = *n < 18_446_744_073_709_551_616.0;
                #[cfg(not(target_pointer_width = "64"))]
                let in_range = *n <= (usize::MAX as f64);
                if in_range {
                    let u = *n as usize;
                    if (u as f64) == *n {
                        return Some(u);
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_usize().and_then(|n| u32::try_from(n).ok())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
}

pub fn parse_json(bytes: &[u8]) -> Result<Json, &'static str> {
    let mut p = Parser {
        b: bytes,
        i: 0,
        depth: 0,
    };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing json");
    }
    Ok(v)
}

pub fn write_json(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Num(n) => {
            if !n.is_finite() || *n == 0.0 {
                out.push('0');
                return;
            }
            let abs = if *n < 0.0 { -*n } else { *n };
            if abs < 9_007_199_254_740_992.0 {
                let iv = *n as i64;
                if (iv as f64) == *n {
                    write_i64(iv, out);
                    return;
                }
            }
            let _ = write!(out, "{n}");
        }
        Json::Str(s) => write_json_str(s, out),
        Json::Arr(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Obj(pairs) => {
            out.push('{');
            for (idx, (k, val)) in pairs.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_str(k, out);
                out.push(':');
                write_json(val, out);
            }
            out.push('}');
        }
    }
}

#[inline]
fn write_i64(v: i64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut n = if v < 0 {
        out.push('-');
        v.unsigned_abs()
    } else {
        v as u64
    };
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

pub fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(s);
        out.push('"');
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Result<u8, &'static str> {
        self.b.get(self.i).copied().ok_or("eof")
    }

    fn bump(&mut self) -> Result<u8, &'static str> {
        let c = self.peek()?;
        self.i += 1;
        Ok(c)
    }

    fn value(&mut self) -> Result<Json, &'static str> {
        self.skip_ws();
        match self.peek()? {
            b'n' => self.lit(b"null", Json::Null),
            b't' => self.lit(b"true", Json::Bool(true)),
            b'f' => self.lit(b"false", Json::Bool(false)),
            b'"' => Ok(Json::Str(self.string()?)),
            b'[' => self.array(),
            b'{' => self.object(),
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err("bad json value"),
        }
    }

    fn lit(&mut self, s: &[u8], v: Json) -> Result<Json, &'static str> {
        if self.b.get(self.i..self.i.saturating_add(s.len())) == Some(s) {
            self.i += s.len();
            Ok(v)
        } else {
            Err("bad literal")
        }
    }

    fn read_hex4(&mut self) -> Result<u16, &'static str> {
        let mut n = 0u16;
        for _ in 0..4 {
            let h = self.bump()?;
            n = (n << 4)
                | match h {
                    b'0'..=b'9' => (h - b'0') as u16,
                    b'a'..=b'f' => (h - b'a' + 10) as u16,
                    b'A'..=b'F' => (h - b'A' + 10) as u16,
                    _ => return Err("bad hex"),
                };
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, &'static str> {
        if self.bump()? != b'"' {
            return Err("string");
        }
        let mut out = String::new();
        let mut seg_start = self.i;
        loop {
            let c = self.bump()?;
            match c {
                b'"' => {
                    let seg =
                        core::str::from_utf8(&self.b[seg_start..self.i - 1]).map_err(|_| "utf8")?;
                    out.push_str(seg);
                    return Ok(out);
                }
                b'\\' => {
                    let seg =
                        core::str::from_utf8(&self.b[seg_start..self.i - 1]).map_err(|_| "utf8")?;
                    out.push_str(seg);
                    let e = self.bump()?;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e as char),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.read_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&u1) {
                                if self.bump()? != b'\\' || self.bump()? != b'u' {
                                    return Err("bad surrogate");
                                }
                                let u2 = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err("bad surrogate");
                                }
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                char::from_u32(cp).ok_or("bad unicode")?
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err("bad surrogate");
                            } else {
                                char::from_u32(u1 as u32).ok_or("bad unicode")?
                            };
                            out.push(ch);
                        }
                        _ => return Err("bad escape"),
                    }
                    seg_start = self.i;
                }
                0..=0x1f => return Err("control char"),
                _ => {}
            }
        }
    }

    fn number(&mut self) -> Result<Json, &'static str> {
        let start = self.i;
        let neg = if self.peek()? == b'-' {
            self.i += 1;
            true
        } else {
            false
        };
        if self.i >= self.b.len() {
            return Err("number");
        }
        let int_start = self.i;
        if self.b[self.i] == b'0' {
            self.i += 1;
        } else if self.b[self.i].is_ascii_digit() {
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        } else {
            return Err("number");
        }
        let mut is_float = false;
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            is_float = true;
            self.i += 1;
            if self.i >= self.b.len() || !self.b[self.i].is_ascii_digit() {
                return Err("frac");
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.b.len() && matches!(self.b[self.i], b'e' | b'E') {
            is_float = true;
            self.i += 1;
            if self.i < self.b.len() && matches!(self.b[self.i], b'+' | b'-') {
                self.i += 1;
            }
            if self.i >= self.b.len() || !self.b[self.i].is_ascii_digit() {
                return Err("exp");
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        // Fast path for exact integers (<= 15 digits fit losslessly in IEEE-754 f64).
        if !is_float && (self.i - int_start) <= 15 {
            let mut acc = 0u64;
            for &d in &self.b[int_start..self.i] {
                acc = acc * 10 + u64::from(d - b'0');
            }
            let n = if neg { -(acc as f64) } else { acc as f64 };
            return Ok(Json::Num(n));
        }
        let s = core::str::from_utf8(&self.b[start..self.i]).map_err(|_| "utf8")?;
        let n: f64 = s.parse().map_err(|_| "parse num")?;
        Ok(Json::Num(n))
    }

    fn array(&mut self) -> Result<Json, &'static str> {
        if self.depth >= MAX_DEPTH {
            return Err("json depth");
        }
        self.depth += 1;
        let res = self.array_inner();
        self.depth -= 1;
        res
    }

    fn array_inner(&mut self) -> Result<Json, &'static str> {
        self.bump()?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b']' => return Ok(Json::Arr(items)),
                _ => return Err("array"),
            }
        }
    }

    fn object(&mut self) -> Result<Json, &'static str> {
        if self.depth >= MAX_DEPTH {
            return Err("json depth");
        }
        self.depth += 1;
        let res = self.object_inner();
        self.depth -= 1;
        res
    }

    fn object_inner(&mut self) -> Result<Json, &'static str> {
        self.bump()?;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.i += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            let k = self.string()?;
            self.skip_ws();
            if self.bump()? != b':' {
                return Err("colon");
            }
            let v = self.value()?;
            pairs.push((k, v));
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b'}' => return Ok(Json::Obj(pairs)),
                _ => return Err("object"),
            }
        }
    }
}
