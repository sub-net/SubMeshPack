//! Bit packing, zigzag, and Stream-VByte-style integer packing. Scalar `no_std`.

use alloc::vec::Vec;

pub fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

pub fn unzigzag_u32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ (-((v & 1) as i32))
}

pub fn write_u32_le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn write_u16_le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn read_u32_le(b: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    if *i + 4 > b.len() {
        return Err("u32 eof");
    }
    let v = u32::from_le_bytes(b[*i..*i + 4].try_into().unwrap());
    *i += 4;
    Ok(v)
}

pub fn read_u16_le(b: &[u8], i: &mut usize) -> Result<u16, &'static str> {
    if *i + 2 > b.len() {
        return Err("u16 eof");
    }
    let v = u16::from_le_bytes(b[*i..*i + 2].try_into().unwrap());
    *i += 2;
    Ok(v)
}

pub fn vbyte_encode(vals: &[u32], out: &mut Vec<u8>) {
    for &v0 in vals {
        let mut v = v0;
        while v >= 128 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
}

pub fn vbyte_decode(bytes: &[u8], count: usize) -> Result<Vec<u32>, &'static str> {
    let mut out = Vec::with_capacity(count);
    let mut i = 0;
    for _ in 0..count {
        if i >= bytes.len() {
            return Err("vbyte eof");
        }
        let b0 = bytes[i];
        i += 1;
        if b0 < 128 {
            out.push(b0 as u32);
            continue;
        }
        let mut v = (b0 & 0x7f) as u32;
        let mut shift = 7u32;
        loop {
            if i >= bytes.len() {
                return Err("vbyte eof");
            }
            let b = bytes[i];
            i += 1;
            v |= ((b & 0x7f) as u32) << shift;
            if b < 128 {
                break;
            }
            shift += 7;
            if shift > 28 {
                return Err("vbyte overflow");
            }
        }
        out.push(v);
    }
    if i != bytes.len() {
        return Err("vbyte trailing");
    }
    Ok(out)
}

pub fn bitpack_encode(vals: &[u32], out: &mut Vec<u8>) -> u8 {
    let mut max = 0u32;
    for &v in vals {
        if v > max {
            max = v;
        }
    }
    let bits = if max == 0 {
        1
    } else {
        (32 - max.leading_zeros()) as u8
    };
    out.push(bits);
    let mut acc = 0u64;
    let mut n = 0u8;
    for &v in vals {
        acc |= (v as u64) << n;
        n += bits;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    }
    if n > 0 {
        out.push(acc as u8);
    }
    bits
}

pub fn bitpack_decode(bytes: &[u8], count: usize) -> Result<Vec<u32>, &'static str> {
    if bytes.is_empty() {
        return Err("bitpack empty");
    }
    let bits = bytes[0];
    if bits == 0 || bits > 32 {
        return Err("bitpack bits");
    }
    let mut out = Vec::with_capacity(count);
    let mut acc = 0u64;
    let mut n = 0u8;
    let mut i = 1;
    let mask = if bits == 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    for _ in 0..count {
        while n < bits {
            if i + 8 <= bytes.len() && n <= 56 {
                let mut w = [0u8; 8];
                w.copy_from_slice(&bytes[i..i + 8]);
                acc |= u64::from_le_bytes(w) << n;
                let take = ((64 - n) / 8) as usize;
                i += take;
                n += (take * 8) as u8;
            } else {
                if i >= bytes.len() {
                    return Err("bitpack eof");
                }
                acc |= (bytes[i] as u64) << n;
                i += 1;
                n += 8;
            }
        }
        out.push((acc as u32) & mask);
        acc >>= bits;
        n -= bits;
    }
    Ok(out)
}

pub struct BitWriter {
    pub buf: Vec<u8>,
    acc: u64,
    n: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            n: 0,
        }
    }

    pub fn put(&mut self, value: u32, bits: u8) {
        self.acc |= (value as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.buf.push(self.acc as u8);
        }
        self.buf
    }
}

pub struct BitReader<'a> {
    b: &'a [u8],
    i: usize,
    acc: u64,
    n: u8,
}

impl<'a> BitReader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self {
            b,
            i: 0,
            acc: 0,
            n: 0,
        }
    }

    pub fn get(&mut self, bits: u8) -> Result<u32, &'static str> {
        while self.n < bits {
            if self.i >= self.b.len() {
                return Err("bits eof");
            }
            self.acc |= (self.b[self.i] as u64) << self.n;
            self.i += 1;
            self.n += 8;
        }
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let v = (self.acc as u32) & mask;
        self.acc >>= bits;
        self.n -= bits;
        Ok(v)
    }
}
