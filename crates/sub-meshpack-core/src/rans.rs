//! Original scalar byte-rANS for a small alphabet. `no_std` + alloc.

use alloc::vec;
use alloc::vec::Vec;

pub const SCALE_BITS: u32 = 12;
pub const SCALE: u32 = 1 << SCALE_BITS;
const RANS_L: u32 = 1 << 23;

pub struct RansDecoder<'a> {
    slot: Vec<u64>,
    bytes: &'a [u8],
    i: usize,
    x: u32,
}

impl<'a> RansDecoder<'a> {
    pub fn new(input: &'a [u8], alphabet: usize) -> Result<Self, &'static str> {
        if input.len() < alphabet * 2 + 4 {
            return Err("rans hdr");
        }
        let mut freq = vec![0u16; alphabet];
        let mut i = 0usize;
        let mut sum = 0u32;
        for s in 0..alphabet {
            let f = u16::from_le_bytes(input[i..i + 2].try_into().unwrap());
            freq[s] = f;
            sum += f as u32;
            i += 2;
        }
        if sum != SCALE {
            return Err("rans scale");
        }
        let mut slot = vec![0u64; SCALE as usize];
        let mut c = 0u32;
        for s in 0..alphabet {
            let f = freq[s] as u32;
            let packed = (s as u64) | ((f as u64) << 9) | ((c as u64) << 22);
            for k in 0..f {
                slot[(c + k) as usize] = packed;
            }
            c += f;
        }
        let x = u32::from_le_bytes(input[i..i + 4].try_into().unwrap());
        i += 4;
        Ok(Self {
            slot,
            bytes: input,
            i,
            x,
        })
    }

    pub fn next(&mut self) -> Result<u16, &'static str> {
        let packed = self.slot[(self.x & (SCALE - 1)) as usize];
        let s = (packed & 0x1ff) as u16;
        let f = ((packed >> 9) & 0x1fff) as u32;
        let st = (packed >> 22) as u32;
        self.x = f * (self.x >> SCALE_BITS) + (self.x & (SCALE - 1)) - st;
        while self.x < RANS_L {
            if self.i >= self.bytes.len() {
                return Err("rans eof");
            }
            self.x = (self.x << 8) | (self.bytes[self.i] as u32);
            self.i += 1;
        }
        Ok(s)
    }
}

pub fn compress_symbols_il(symbols: &[u16], alphabet: usize) -> Vec<u8> {
    let freq = normalize(symbols, alphabet);
    let mut cum = vec![0u32; alphabet];
    let mut c = 0u32;
    for s in 0..alphabet {
        cum[s] = c;
        c += freq[s] as u32;
    }
    let mut states = [RANS_L; 4];
    let mut out_rev: Vec<u8> = Vec::new();
    for i in (0..symbols.len()).rev() {
        let sidx = i & 3;
        let s = symbols[i] as usize;
        let f = freq[s] as u32;
        let st = cum[s];
        let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
        let mut x = states[sidx];
        while x >= x_max {
            out_rev.push((x & 0xff) as u8);
            x >>= 8;
        }
        states[sidx] = ((x / f) << SCALE_BITS) + (x % f) + st;
    }
    let mut out = Vec::with_capacity(alphabet * 2 + 16 + out_rev.len());
    for s in 0..alphabet {
        out.extend_from_slice(&freq[s].to_le_bytes());
    }
    for st in states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for b in out_rev.iter().rev() {
        out.push(*b);
    }
    out
}

pub struct RansDecoderIl<'a> {
    slot: Vec<u64>,
    bytes: &'a [u8],
    i: usize,
    states: [u32; 4],
    n: usize,
}

impl<'a> RansDecoderIl<'a> {
    pub fn new(input: &'a [u8], alphabet: usize) -> Result<Self, &'static str> {
        if input.len() < alphabet * 2 + 16 {
            return Err("rans il hdr");
        }
        let mut freq = vec![0u16; alphabet];
        let mut i = 0usize;
        let mut sum = 0u32;
        for s in 0..alphabet {
            let f = u16::from_le_bytes(input[i..i + 2].try_into().unwrap());
            freq[s] = f;
            sum += f as u32;
            i += 2;
        }
        if sum != SCALE {
            return Err("rans scale");
        }
        let mut slot = vec![0u64; SCALE as usize];
        let mut c = 0u32;
        for s in 0..alphabet {
            let f = freq[s] as u32;
            let packed = (s as u64) | ((f as u64) << 9) | ((c as u64) << 22);
            for k in 0..f {
                slot[(c + k) as usize] = packed;
            }
            c += f;
        }
        let mut states = [0u32; 4];
        for s in 0..4 {
            states[s] = u32::from_le_bytes(input[i..i + 4].try_into().unwrap());
            i += 4;
        }
        Ok(Self {
            slot,
            bytes: input,
            i,
            states,
            n: 0,
        })
    }

    pub fn next(&mut self) -> Result<u16, &'static str> {
        let sidx = self.n & 3;
        self.n += 1;
        let mut x = self.states[sidx];
        let packed = self.slot[(x & (SCALE - 1)) as usize];
        let s = (packed & 0x1ff) as u16;
        let f = ((packed >> 9) & 0x1fff) as u32;
        let st = (packed >> 22) as u32;
        x = f * (x >> SCALE_BITS) + (x & (SCALE - 1)) - st;
        while x < RANS_L {
            if self.i >= self.bytes.len() {
                return Err("rans eof");
            }
            x = (x << 8) | (self.bytes[self.i] as u32);
            self.i += 1;
        }
        self.states[sidx] = x;
        Ok(s)
    }
}

pub fn compress_symbols(symbols: &[u16], alphabet: usize) -> Vec<u8> {
    let freq = normalize(symbols, alphabet);
    let mut cum = vec![0u32; alphabet];
    let mut c = 0u32;
    for s in 0..alphabet {
        cum[s] = c;
        c += freq[s] as u32;
    }
    let mut x = RANS_L;
    let mut out_rev: Vec<u8> = Vec::new();
    for &sym in symbols.iter().rev() {
        let s = sym as usize;
        let f = freq[s] as u32;
        let st = cum[s];
        let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
        while x >= x_max {
            out_rev.push((x & 0xff) as u8);
            x >>= 8;
        }
        x = ((x / f) << SCALE_BITS) + (x % f) + st;
    }
    let mut out = Vec::with_capacity(4 + alphabet * 2 + 4 + out_rev.len());
    for s in 0..alphabet {
        out.extend_from_slice(&freq[s].to_le_bytes());
    }
    out.extend_from_slice(&x.to_le_bytes());
    for b in out_rev.iter().rev() {
        out.push(*b);
    }
    out
}

pub fn decompress_symbols(
    input: &[u8],
    nsym: usize,
    alphabet: usize,
) -> Result<Vec<u16>, &'static str> {
    let mut dec = RansDecoder::new(input, alphabet)?;
    let mut out = Vec::with_capacity(nsym);
    for _ in 0..nsym {
        out.push(dec.next()?);
    }
    Ok(out)
}

fn normalize(symbols: &[u16], alphabet: usize) -> Vec<u16> {
    let mut counts = vec![0u32; alphabet];
    for &s in symbols {
        counts[s as usize] += 1;
    }
    let n = symbols.len() as u32;
    let mut freq = vec![0u16; alphabet];
    if n == 0 {
        freq[0] = SCALE as u16;
        return freq;
    }
    let mut used = 0usize;
    let mut assigned = 0u32;
    let mut best = 0usize;
    for s in 0..alphabet {
        if counts[s] == 0 {
            continue;
        }
        used += 1;
        let mut f = ((counts[s] as u64 * SCALE as u64) / n as u64) as u32;
        if f == 0 {
            f = 1;
        }
        freq[s] = f as u16;
        assigned += f;
        if counts[s] > counts[best] {
            best = s;
        }
    }
    if used == 0 {
        freq[0] = SCALE as u16;
        return freq;
    }
    if assigned < SCALE {
        freq[best] = (freq[best] as u32 + (SCALE - assigned)) as u16;
    } else if assigned > SCALE {
        let mut extra = assigned - SCALE;
        while extra > 0 {
            let mut pick = best;
            for s in 0..alphabet {
                if freq[s] > freq[pick] {
                    pick = s;
                }
            }
            if freq[pick] <= 1 {
                break;
            }
            freq[pick] -= 1;
            extra -= 1;
        }
    }
    freq
}
