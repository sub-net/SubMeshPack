//! Tiny JSON reader for the glTF subset used by the sample GLBs.

use alloc::string::String;
use alloc::vec::Vec;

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

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Num(n) if *n >= 0.0 && *n <= (usize::MAX as f64) => Some(*n as usize),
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
    let mut p = Parser { b: bytes, i: 0 };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing json");
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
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
        if self.b.get(self.i..self.i + s.len()) == Some(s) {
            self.i += s.len();
            Ok(v)
        } else {
            Err("bad literal")
        }
    }

    fn string(&mut self) -> Result<String, &'static str> {
        if self.bump()? != b'"' {
            return Err("string");
        }
        let mut out = String::new();
        loop {
            let c = self.bump()?;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.bump()?;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e as char),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut n = 0u32;
                            for _ in 0..4 {
                                let h = self.bump()?;
                                n = (n << 4)
                                    | match h {
                                        b'0'..=b'9' => (h - b'0') as u32,
                                        b'a'..=b'f' => (h - b'a' + 10) as u32,
                                        b'A'..=b'F' => (h - b'A' + 10) as u32,
                                        _ => return Err("bad hex"),
                                    };
                            }
                            out.push(char::from_u32(n).ok_or("bad unicode")?);
                        }
                        _ => return Err("bad escape"),
                    }
                }
                _ => out.push(c as char),
            }
        }
    }

    fn number(&mut self) -> Result<Json, &'static str> {
        let start = self.i;
        if self.peek()? == b'-' {
            self.i += 1;
        }
        if self.i >= self.b.len() {
            return Err("number");
        }
        if self.b[self.i] == b'0' {
            self.i += 1;
        } else if self.b[self.i].is_ascii_digit() {
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        } else {
            return Err("number");
        }
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            self.i += 1;
            if self.i >= self.b.len() || !self.b[self.i].is_ascii_digit() {
                return Err("frac");
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.b.len() && matches!(self.b[self.i], b'e' | b'E') {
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
        let s = core::str::from_utf8(&self.b[start..self.i]).map_err(|_| "utf8")?;
        let n: f64 = s.parse().map_err(|_| "parse num")?;
        Ok(Json::Num(n))
    }

    fn array(&mut self) -> Result<Json, &'static str> {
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
