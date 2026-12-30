//! Original LZ77 + canonical Huffman byte codec. Large window, scalar decode.

use crate::rans;
use alloc::vec;
use alloc::vec::Vec;

const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 65535;
const HASH_BITS: usize = 17;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_CHAIN: usize = 192;
const NIL: u32 = u32::MAX;

const SYM_END: u16 = 256;
const SYM_MATCH8: u16 = 257;
const SYM_MATCH16: u16 = 258;
const NSYM: usize = 259;
const MAX_BITS: u8 = 15;

pub fn compress(input: &[u8]) -> Vec<u8> {
    let stored = {
        let mut o = Vec::with_capacity(5 + input.len());
        o.push(0);
        o.extend_from_slice(&(input.len() as u32).to_le_bytes());
        o.extend_from_slice(input);
        o
    };
    if input.len() < 16 {
        return stored;
    }
    let packed = compress_lz_huff(input);
    if packed.len() < stored.len() {
        packed
    } else {
        stored
    }
}

/// LZ77 + rANS. Same match parse as the Huffman path, faster scalar entropy decode.
pub fn compress_rans(input: &[u8]) -> Vec<u8> {
    let stored = {
        let mut o = Vec::with_capacity(5 + input.len());
        o.push(0);
        o.extend_from_slice(&(input.len() as u32).to_le_bytes());
        o.extend_from_slice(input);
        o
    };
    if input.len() < 16 {
        return stored;
    }
    let packed = compress_lz_rans(input);
    if packed.len() < stored.len() {
        packed
    } else {
        stored
    }
}

pub fn decompress(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    if input.is_empty() {
        return Err("empty packed");
    }
    match input[0] {
        0 => {
            if input.len() < 5 {
                return Err("stored hdr");
            }
            let n = u32::from_le_bytes(input[1..5].try_into().unwrap()) as usize;
            if input.len() != 5 + n {
                return Err("stored len");
            }
            Ok(input[5..].to_vec())
        }
        1 => decompress_lz_huff(&input[1..]),
        2 => decompress_lz_rans(&input[1..]),
        _ => Err("packed method"),
    }
}

fn hash4(b: &[u8], i: usize) -> usize {
    let v = u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

struct LzParse {
    symbols: Vec<u16>,
    extras: Vec<u8>,
    offsets: Vec<u32>,
}

fn compress_lz_huff(input: &[u8]) -> Vec<u8> {
    let parsed = lz_parse(input);
    let n = input.len();
    let symbols = parsed.symbols;
    let extras = parsed.extras;
    let offsets = parsed.offsets;

    let lens = huffman_lengths(&symbols);
    let codes = canonical_codes(&lens);
    let mut bw = MsbWriter::new();
    for &s in &symbols {
        let (code, bits) = codes[s as usize];
        bw.put(code, bits);
    }
    let payload = bw.finish();

    let mut out = Vec::new();
    out.push(1);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(symbols.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(extras.len() as u32).to_le_bytes());
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    for &l in &lens {
        out.push(l);
    }
    out.extend_from_slice(&payload);
    out.extend_from_slice(&extras);
    for &off in &offsets {
        let mut v = off;
        while v >= 128 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    out
}

fn compress_lz_rans(input: &[u8]) -> Vec<u8> {
    let parsed = lz_parse(input);
    let n = input.len();
    let payload = rans::compress_symbols(&parsed.symbols, NSYM);
    let mut out = Vec::new();
    out.push(2);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.symbols.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.extras.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.offsets.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&parsed.extras);
    for &off in &parsed.offsets {
        let mut v = off;
        while v >= 128 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    out
}

fn lz_parse(input: &[u8]) -> LzParse {
    let n = input.len();
    let mut head = vec![NIL; HASH_SIZE];
    let mut prev = vec![NIL; n];
    let mut symbols: Vec<u16> = Vec::with_capacity(n / 2);
    let mut extras: Vec<u8> = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();

    let mut i = 0;
    while i < n {
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        if i + MIN_MATCH <= n {
            let h = hash4(input, i);
            let mut cand = head[h];
            let mut chain = 0;
            let max_len = (n - i).min(MAX_MATCH);
            while cand != NIL && chain < MAX_CHAIN {
                let pos = cand as usize;
                if pos < i {
                    let off = i - pos;
                    if input[pos] == input[i]
                        && input[pos + 1] == input[i + 1]
                        && input[pos + 2] == input[i + 2]
                        && input[pos + 3] == input[i + 3]
                    {
                        let mut len = 4;
                        while len < max_len && input[pos + len] == input[i + len] {
                            len += 1;
                        }
                        if len > best_len {
                            best_len = len;
                            best_off = off;
                            if len == max_len {
                                break;
                            }
                        }
                    }
                }
                cand = prev[pos];
                chain += 1;
            }
            prev[i] = head[h];
            head[h] = i as u32;
        }

        if best_len >= MIN_MATCH {
            let extra = best_len - MIN_MATCH;
            if extra <= 255 {
                symbols.push(SYM_MATCH8);
                extras.push(extra as u8);
            } else {
                symbols.push(SYM_MATCH16);
                extras.extend_from_slice(&(extra as u16).to_le_bytes());
            }
            offsets.push(best_off as u32);
            let end = i + best_len;
            i += 1;
            while i < end {
                if i + MIN_MATCH <= n {
                    let h = hash4(input, i);
                    prev[i] = head[h];
                    head[h] = i as u32;
                }
                i += 1;
            }
        } else {
            symbols.push(input[i] as u16);
            i += 1;
        }
    }
    symbols.push(SYM_END);
    LzParse {
        symbols,
        extras,
        offsets,
    }
}

fn decompress_lz_huff(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    if input.len() < 20 + NSYM {
        return Err("lz hdr");
    }
    let raw_len = u32::from_le_bytes(input[0..4].try_into().unwrap()) as usize;
    let nsym = u32::from_le_bytes(input[4..8].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(input[8..12].try_into().unwrap()) as usize;
    let extras_len = u32::from_le_bytes(input[12..16].try_into().unwrap()) as usize;
    let n_off = u32::from_le_bytes(input[16..20].try_into().unwrap()) as usize;
    let mut i = 20;
    if i + NSYM > input.len() {
        return Err("lens");
    }
    let mut lens = [0u8; NSYM];
    lens.copy_from_slice(&input[i..i + NSYM]);
    i += NSYM;
    if i + payload_len + extras_len > input.len() {
        return Err("payload");
    }
    let payload = &input[i..i + payload_len];
    i += payload_len;
    let extras = &input[i..i + extras_len];
    i += extras_len;
    let off_bytes = &input[i..];

    let table = decode_table(&lens)?;
    let mut br = MsbReader::new(payload);
    let mut out = Vec::with_capacity(raw_len);
    let mut extra_i = 0usize;
    let mut off_i = 0usize;
    let mut seen = 0usize;
    let mut offsets_read = 0usize;
    while seen < nsym {
        let sym = decode_sym(&mut br, &table)?;
        seen += 1;
        if sym == SYM_END {
            break;
        }
        if sym < 256 {
            if out.len() >= raw_len {
                return Err("lit overflow");
            }
            out.push(sym as u8);
            continue;
        }
        let extra = if sym == SYM_MATCH8 {
            if extra_i >= extras.len() {
                return Err("extra8");
            }
            let e = extras[extra_i] as usize;
            extra_i += 1;
            e
        } else if sym == SYM_MATCH16 {
            if extra_i + 2 > extras.len() {
                return Err("extra16");
            }
            let e = u16::from_le_bytes(extras[extra_i..extra_i + 2].try_into().unwrap()) as usize;
            extra_i += 2;
            e
        } else {
            return Err("bad sym");
        };
        let mut shift = 0;
        let mut off = 0u32;
        loop {
            if off_i >= off_bytes.len() {
                return Err("off eof");
            }
            let b = off_bytes[off_i];
            off_i += 1;
            off |= ((b & 0x7f) as u32) << shift;
            if b < 128 {
                break;
            }
            shift += 7;
            if shift > 28 {
                return Err("off overflow");
            }
        }
        offsets_read += 1;
        let len = MIN_MATCH + extra;
        let off = off as usize;
        if off == 0 || off > out.len() || out.len() + len > raw_len {
            return Err("bad match");
        }
        let start = out.len() - off;
        if off >= len {
            out.extend_from_within(start..start + len);
        } else {
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
    if out.len() != raw_len || extra_i != extras_len || offsets_read != n_off {
        return Err("lz size");
    }
    Ok(out)
}

fn decompress_lz_rans(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    if input.len() < 20 {
        return Err("rans lz hdr");
    }
    let raw_len = u32::from_le_bytes(input[0..4].try_into().unwrap()) as usize;
    let nsym = u32::from_le_bytes(input[4..8].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(input[8..12].try_into().unwrap()) as usize;
    let extras_len = u32::from_le_bytes(input[12..16].try_into().unwrap()) as usize;
    let n_off = u32::from_le_bytes(input[16..20].try_into().unwrap()) as usize;
    let mut i = 20;
    if i + payload_len + extras_len > input.len() {
        return Err("rans payload");
    }
    let payload = &input[i..i + payload_len];
    i += payload_len;
    let extras = &input[i..i + extras_len];
    i += extras_len;
    let off_bytes = &input[i..];

    let mut rans_dec = rans::RansDecoder::new(payload, NSYM)?;
    let mut out = Vec::with_capacity(raw_len);
    unsafe {
        out.set_len(raw_len);
    }
    let mut out_len = 0usize;
    let mut extra_i = 0usize;
    let mut off_i = 0usize;
    let mut offsets_read = 0usize;
    let mut seen = 0usize;
    while seen < nsym {
        let sym = rans_dec.next()?;
        seen += 1;
        if sym == SYM_END {
            break;
        }
        if sym < 256 {
            if out_len >= raw_len {
                return Err("lit overflow");
            }
            out[out_len] = sym as u8;
            out_len += 1;
            continue;
        }
        let extra = if sym == SYM_MATCH8 {
            if extra_i >= extras.len() {
                return Err("extra8");
            }
            let e = extras[extra_i] as usize;
            extra_i += 1;
            e
        } else if sym == SYM_MATCH16 {
            if extra_i + 2 > extras.len() {
                return Err("extra16");
            }
            let e = u16::from_le_bytes(extras[extra_i..extra_i + 2].try_into().unwrap()) as usize;
            extra_i += 2;
            e
        } else {
            return Err("bad sym");
        };
        let off = read_vbyte_off(off_bytes, &mut off_i)? as usize;
        offsets_read += 1;
        let len = MIN_MATCH + extra;
        if off == 0 || off > out_len || out_len + len > raw_len {
            return Err("bad match");
        }
        let start = out_len - off;
        if off >= len {
            out.copy_within(start..start + len, out_len);
        } else {
            for k in 0..len {
                out[out_len + k] = out[start + k];
            }
        }
        out_len += len;
    }
    if out_len != raw_len || extra_i != extras_len || offsets_read != n_off {
        return Err("rans lz size");
    }
    Ok(out)
}

fn read_vbyte_off(bytes: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    let mut shift = 0;
    let mut off = 0u32;
    loop {
        if *i >= bytes.len() {
            return Err("off eof");
        }
        let b = bytes[*i];
        *i += 1;
        off |= ((b & 0x7f) as u32) << shift;
        if b < 128 {
            return Ok(off);
        }
        shift += 7;
        if shift > 28 {
            return Err("off overflow");
        }
    }
}

fn decode_sym(br: &mut MsbReader, table: &[(u16, u8); 1 << MAX_BITS]) -> Result<u16, &'static str> {
    let peek = br.peek(MAX_BITS)?;
    let (sym, len) = table[peek as usize];
    if len == 0 {
        return Err("bad code");
    }
    br.consume(len)?;
    Ok(sym)
}

fn decode_table(lens: &[u8; NSYM]) -> Result<[(u16, u8); 1 << MAX_BITS], &'static str> {
    let codes = canonical_codes(lens);
    let mut table = [(0u16, 0u8); 1 << MAX_BITS];
    for sym in 0..NSYM {
        let bits = lens[sym];
        if bits == 0 {
            continue;
        }
        if bits > MAX_BITS {
            return Err("len");
        }
        let (code, _) = codes[sym];
        let fill = 1u32 << (MAX_BITS - bits);
        let base = code << (MAX_BITS - bits);
        for k in 0..fill {
            table[(base | k) as usize] = (sym as u16, bits);
        }
    }
    Ok(table)
}

struct MsbWriter {
    buf: Vec<u8>,
    acc: u64,
    n: u8,
}

impl MsbWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            n: 0,
        }
    }

    fn put(&mut self, value: u32, bits: u8) {
        if bits == 0 {
            return;
        }
        self.acc = (self.acc << bits) | (value as u64);
        self.n += bits;
        while self.n >= 8 {
            let shift = self.n - 8;
            self.buf.push((self.acc >> shift) as u8);
            self.n -= 8;
            self.acc &= (1u64 << self.n) - 1;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.buf.push((self.acc << (8 - self.n)) as u8);
        }
        self.buf
    }
}

struct MsbReader<'a> {
    b: &'a [u8],
    i: usize,
    acc: u64,
    n: u8,
}

impl<'a> MsbReader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self {
            b,
            i: 0,
            acc: 0,
            n: 0,
        }
    }

    fn fill(&mut self, bits: u8) -> Result<(), &'static str> {
        while self.n < bits {
            if self.i + 4 <= self.b.len() && self.n <= 32 {
                let w = u32::from_be_bytes(self.b[self.i..self.i + 4].try_into().unwrap());
                self.acc = (self.acc << 32) | (w as u64);
                self.i += 4;
                self.n += 32;
            } else {
                let byte = if self.i < self.b.len() {
                    let v = self.b[self.i];
                    self.i += 1;
                    v
                } else {
                    0
                };
                self.acc = (self.acc << 8) | (byte as u64);
                self.n += 8;
            }
        }
        Ok(())
    }

    fn peek(&mut self, bits: u8) -> Result<u32, &'static str> {
        self.fill(bits)?;
        let shift = self.n - bits;
        Ok(((self.acc >> shift) as u32) & ((1u32 << bits) - 1))
    }

    fn consume(&mut self, bits: u8) -> Result<(), &'static str> {
        self.fill(bits)?;
        self.n -= bits;
        self.acc &= if self.n == 0 { 0 } else { (1u64 << self.n) - 1 };
        Ok(())
    }
}

fn huffman_lengths(symbols: &[u16]) -> [u8; NSYM] {
    let mut freq = [0u32; NSYM];
    for &s in symbols {
        freq[s as usize] += 1;
    }
    loop {
        let lens = build_lengths(&freq);
        if lens.iter().copied().max().unwrap_or(0) <= MAX_BITS {
            return lens;
        }
        for f in freq.iter_mut() {
            if *f > 0 {
                *f = (*f + 1) / 2;
            }
        }
    }
}

fn build_lengths(freq: &[u32; NSYM]) -> [u8; NSYM] {
    let mut lens = [0u8; NSYM];
    let mut nodes: Vec<(u32, i32, i32)> = Vec::new(); // freq, left, right; leaf right=-1, left=sym
    let mut live: Vec<usize> = Vec::new();
    for s in 0..NSYM {
        if freq[s] > 0 {
            let id = nodes.len();
            nodes.push((freq[s], s as i32, -1));
            live.push(id);
        }
    }
    if live.is_empty() {
        lens[0] = 1;
        return lens;
    }
    if live.len() == 1 {
        lens[nodes[live[0]].1 as usize] = 1;
        return lens;
    }
    while live.len() > 1 {
        let mut a = 0usize;
        let mut b = 1usize;
        if nodes[live[b]].0 < nodes[live[a]].0 {
            core::mem::swap(&mut a, &mut b);
        }
        for i in 2..live.len() {
            let f = nodes[live[i]].0;
            if f < nodes[live[a]].0 {
                b = a;
                a = i;
            } else if f < nodes[live[b]].0 {
                b = i;
            }
        }
        let ia = live[a];
        let ib = live[b];
        let parent = nodes.len();
        nodes.push((nodes[ia].0 + nodes[ib].0, ia as i32, ib as i32));
        // remove a,b
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        live.swap_remove(hi);
        live.swap_remove(lo);
        live.push(parent);
    }
    fn walk(nodes: &[(u32, i32, i32)], id: usize, depth: u8, lens: &mut [u8; NSYM]) {
        let (_, l, r) = nodes[id];
        if r < 0 {
            lens[l as usize] = depth.max(1);
            return;
        }
        walk(nodes, l as usize, depth + 1, lens);
        walk(nodes, r as usize, depth + 1, lens);
    }
    walk(&nodes, live[0], 0, &mut lens);
    lens
}

fn canonical_codes(lens: &[u8; NSYM]) -> [(u32, u8); NSYM] {
    let mut bl_count = [0u32; (MAX_BITS as usize) + 1];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; (MAX_BITS as usize) + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_BITS {
        code = (code + bl_count[(bits - 1) as usize]) << 1;
        next_code[bits as usize] = code;
    }
    let mut out = [(0u32, 0u8); NSYM];
    for sym in 0..NSYM {
        let l = lens[sym];
        if l == 0 {
            continue;
        }
        out[sym] = (next_code[l as usize], l);
        next_code[l as usize] += 1;
    }
    out
}
