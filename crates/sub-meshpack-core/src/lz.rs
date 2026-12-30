//! Original LZ77 + scalar byte-rANS codec. Large window, scalar decode.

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

/// Cap upfront pre-allocation on untrusted `raw_len` headers; output still grows
/// dynamically as valid bytes are decoded.
const MAX_PREALLOC: usize = 1 << 20;

/// LZ77 + rANS (method `2`), falling back to stored (method `0`) when smaller.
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
            if 5usize.checked_add(n) != Some(input.len()) {
                return Err("stored len");
            }
            Ok(input[5..].to_vec())
        }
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

fn decompress_lz_rans(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    if input.len() < 20 {
        return Err("rans lz hdr");
    }
    let raw_len = u32::from_le_bytes(input[0..4].try_into().unwrap()) as usize;
    let nsym = u32::from_le_bytes(input[4..8].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(input[8..12].try_into().unwrap()) as usize;
    let extras_len = u32::from_le_bytes(input[12..16].try_into().unwrap()) as usize;
    let n_off = u32::from_le_bytes(input[16..20].try_into().unwrap()) as usize;
    let i = 20usize;
    let payload_end = i.checked_add(payload_len).ok_or("rans payload")?;
    let extras_end = payload_end.checked_add(extras_len).ok_or("rans payload")?;
    if extras_end > input.len() {
        return Err("rans payload");
    }
    let payload = &input[i..payload_end];
    let extras = &input[payload_end..extras_end];
    let off_bytes = &input[extras_end..];

    let mut rans_dec = rans::RansDecoder::new(payload, NSYM)?;
    let prealloc = raw_len
        .min(input.len().saturating_mul(16).max(1024))
        .min(MAX_PREALLOC);
    let mut out = Vec::with_capacity(prealloc);
    let mut extra_i = 0usize;
    let mut off_i = 0usize;
    let mut offsets_read = 0usize;
    let mut seen = 0usize;
    while seen < nsym {
        let sym = rans_dec.decode_sym()?;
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
            let next_extra = extra_i.checked_add(2).ok_or("extra16")?;
            if next_extra > extras.len() {
                return Err("extra16");
            }
            let e = u16::from_le_bytes(extras[extra_i..next_extra].try_into().unwrap()) as usize;
            extra_i = next_extra;
            e
        } else {
            return Err("bad sym");
        };
        let off = read_vbyte_off(off_bytes, &mut off_i)? as usize;
        offsets_read += 1;
        let len = MIN_MATCH + extra;
        let next_len = out.len().checked_add(len).ok_or("bad match")?;
        if off == 0 || off > out.len() || next_len > raw_len {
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
    if out.len() != raw_len
        || extra_i != extras_len
        || offsets_read != n_off
        || off_i != off_bytes.len()
    {
        return Err("rans lz size");
    }
    Ok(out)
}

fn read_vbyte_off(bytes: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    let mut shift = 0u32;
    let mut off = 0u32;
    loop {
        if *i >= bytes.len() {
            return Err("off eof");
        }
        let b = bytes[*i];
        *i += 1;
        if shift == 28 && b >= 16 {
            return Err("off overflow");
        }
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
