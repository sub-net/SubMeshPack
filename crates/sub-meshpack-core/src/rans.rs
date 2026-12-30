//! 4-way 16-bit-renorm branchless rANS byte codec (`#![no_std]` + `alloc`, zero `unsafe`).

use crate::int_codec::MAX_ELEMS;
use alloc::vec;
use alloc::vec::Vec;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
const RANS_L: u32 = 1 << 16;

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`(x >> 20) < w`), `x < w * 2^20`, so:
/// - `u64::from(x) * RECIP_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_U64[w]) >> 44) as u32 == x / w` with zero error
///   for all `w in 1..=4096` and all `x < (w << 20)`.
static RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[inline(always)]
fn rans_div(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RECIP_U64[width as usize]) >> 44) as u32
}

/// Normalize symbol counts into frequencies summing to `PROB_SCALE` (4096),
/// preserving `freq[s] >= 1` for every symbol with `counts[s] > 0`.
fn normalize_counts(counts: &[u64; 256]) -> [u32; 256] {
    let mut freq = [0u32; 256];
    let mut used = 0u32;
    let mut total = 0u64;
    for &c in counts {
        if c != 0 {
            used += 1;
            total += c;
        }
    }
    if total == 0 {
        freq[0] = PROB_SCALE;
        return freq;
    }
    let mut end = 0u32;
    let mut cur = total / 2;
    let rem = u64::from(PROB_SCALE - used);
    for (i, &c) in counts.iter().enumerate() {
        if c != 0 {
            cur += c * rem;
            let next = (cur / total) as u32;
            freq[i] = 1 + next - end;
            end = next;
        }
    }
    freq
}

/// Encode a byte slice using 4-way 16-bit-renorm rANS.
///
/// Format:
/// - Empty input (`data.is_empty()`): 0 bytes.
/// - Non-empty input:
///   - 32-byte nonzero symbol bitmask (`bit s` = `freq[s] > 0`)
///   - 1-or-2-byte varint `freq[s]` for each set bit (`<128` -> 1B, else `(f & 0x7F)|0x80`, `f >> 7`)
///   - If single-symbol (`freq[s] == 4096`): 0 state/payload bytes (fast-path).
///   - Otherwise: 4 little-endian `u32` final states followed by little-endian `u16` renorm words
///     in forward decode order.
pub fn encode_rans4(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let freq = normalize_counts(&counts);

    let mut mask = [0u8; 32];
    let mut single_sym = None;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            mask[s >> 3] |= 1u8 << (s & 7);
            if f == PROB_SCALE {
                single_sym = Some(s as u8);
            }
        }
    }

    let mut out = Vec::with_capacity(if single_sym.is_some() {
        34
    } else {
        128 + data.len()
    });
    out.extend_from_slice(&mask);
    for &f in &freq {
        if f != 0 {
            if f < 128 {
                out.push(f as u8);
            } else {
                out.push(((f & 0x7F) | 0x80) as u8);
                out.push((f >> 7) as u8);
            }
        }
    }

    if single_sym.is_some() {
        return out;
    }

    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for (c, &f) in cum.iter_mut().zip(freq.iter()) {
        *c = acc;
        acc += f;
    }

    let mut state = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(data.len() / 2 + 16);
    for (i, &sym_u8) in data.iter().enumerate().rev() {
        let sym = sym_u8 as usize;
        let w = freq[sym];
        let x = &mut state[i & 3];
        if (*x >> (32 - PROB_BITS)) >= w {
            words_rev.push(*x as u16);
            *x >>= 16;
        }
        let q = rans_div(*x, w);
        *x = *x + q * (PROB_SCALE - w) + cum[sym];
    }

    for s in state {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.reserve(words_rev.len() * 2);
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[inline(always)]
fn refill_scalar(stream: &[u8], bpos: &mut usize, s: &mut u32) -> Result<(), &'static str> {
    if *s < RANS_L {
        let end = bpos.checked_add(2).ok_or("rans eof")?;
        if end > stream.len() {
            return Err("rans eof");
        }
        let w = u16::from_le_bytes([stream[*bpos], stream[*bpos + 1]]);
        *s = (*s << 16) | u32::from(w);
        *bpos = end;
    }
    Ok(())
}

/// Decode a 4-way 16-bit-renorm rANS stream of exact output length `out_len`.
pub fn decode_rans4(input: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    if out_len > MAX_ELEMS {
        return Err("rans out_len");
    }
    if out_len == 0 {
        if !input.is_empty() {
            return Err("rans trailing");
        }
        return Ok(Vec::new());
    }
    if input.len() < 32 {
        return Err("rans hdr");
    }

    let mut freq = [0u32; 256];
    let mut pos = 32usize;
    let mut sum = 0u32;
    let mut single_sym = None;

    for (byte_idx, &m) in input[..32].iter().enumerate() {
        if m == 0 {
            continue;
        }
        for bit in 0..8usize {
            if (m & (1u8 << bit)) != 0 {
                if pos >= input.len() {
                    return Err("rans hdr");
                }
                let b0 = input[pos];
                pos += 1;
                let f = if (b0 & 0x80) == 0 {
                    u32::from(b0)
                } else {
                    if pos >= input.len() {
                        return Err("rans hdr");
                    }
                    let b1 = input[pos];
                    pos += 1;
                    let v = u32::from(b0 & 0x7F) | (u32::from(b1) << 7);
                    if v < 128 {
                        return Err("rans varint");
                    }
                    v
                };
                if f == 0 || f > PROB_SCALE || sum + f > PROB_SCALE {
                    return Err("rans freq");
                }
                let sym = (byte_idx << 3) | bit;
                freq[sym] = f;
                sum += f;
                if f == PROB_SCALE {
                    single_sym = Some(sym as u8);
                }
            }
        }
    }

    if sum != PROB_SCALE {
        return Err("rans scale");
    }

    if let Some(sym) = single_sym {
        if pos != input.len() {
            return Err("rans trailing");
        }
        return Ok(vec![sym; out_len]);
    }

    let states_end = pos.checked_add(16).ok_or("rans hdr")?;
    if states_end > input.len() {
        return Err("rans state");
    }
    let mut s0 = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
    let mut s1 = u32::from_le_bytes(input[pos + 4..pos + 8].try_into().unwrap());
    let mut s2 = u32::from_le_bytes(input[pos + 8..pos + 12].try_into().unwrap());
    let mut s3 = u32::from_le_bytes(input[pos + 12..pos + 16].try_into().unwrap());
    if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
        return Err("rans state");
    }

    let stream = &input[states_end..];
    if (stream.len() & 1) != 0 {
        return Err("rans stream align");
    }

    // Build 16 KiB decode LUT fitting in L1d: ((freq - 1) << 20) | (cum << 8) | sym.
    let mut lut = [0u32; PROB_SCALE as usize];
    let mut cum = 0u32;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let entry = ((f - 1) << 20) | (cum << 8) | (s as u32);
            let start = cum as usize;
            let end = (cum + f) as usize;
            lut[start..end].fill(entry);
            cum += f;
        }
    }

    // Grow in bounded 1 MiB chunks (multiple of 4) so truncated inputs never trigger huge allocs.
    const CHUNK_CAP: usize = 1 << 20;
    let mut out = Vec::with_capacity(out_len.min(CHUNK_CAP));
    let mut bpos = 0usize;
    let mut done = 0usize;

    while done < out_len {
        let next_end = out_len.min(done + CHUNK_CAP);
        out.resize(next_end, 0);
        let slice = &mut out[done..next_end];
        let mut chunks = slice.chunks_exact_mut(4);
        for chunk in chunks.by_ref() {
            let r0 = s0 & PROB_MASK;
            let r1 = s1 & PROB_MASK;
            let r2 = s2 & PROB_MASK;
            let r3 = s3 & PROB_MASK;
            let e0 = lut[r0 as usize];
            let e1 = lut[r1 as usize];
            let e2 = lut[r2 as usize];
            let e3 = lut[r3 as usize];
            chunk[0] = e0 as u8;
            chunk[1] = e1 as u8;
            chunk[2] = e2 as u8;
            chunk[3] = e3 as u8;
            s0 = ((e0 >> 20) + 1) * (s0 >> PROB_BITS) + (r0 - ((e0 >> 8) & PROB_MASK));
            s1 = ((e1 >> 20) + 1) * (s1 >> PROB_BITS) + (r1 - ((e1 >> 8) & PROB_MASK));
            s2 = ((e2 >> 20) + 1) * (s2 >> PROB_BITS) + (r2 - ((e2 >> 8) & PROB_MASK));
            s3 = ((e3 >> 20) + 1) * (s3 >> PROB_BITS) + (r3 - ((e3 >> 8) & PROB_MASK));

            if bpos + 8 <= stream.len() {
                let word = u64::from_le_bytes(stream[bpos..bpos + 8].try_into().unwrap());
                let f0 = s0 < RANS_L;
                let f1 = s1 < RANS_L;
                let f2 = s2 < RANS_L;
                let f3 = s3 < RANS_L;
                let c1 = u32::from(f0);
                let c2 = c1 + u32::from(f1);
                let c3 = c2 + u32::from(f2);
                let w0 = (word as u32) & 0xFFFF;
                let w1 = ((word >> (16 * c1)) as u32) & 0xFFFF;
                let w2 = ((word >> (16 * c2)) as u32) & 0xFFFF;
                let w3 = ((word >> (16 * c3)) as u32) & 0xFFFF;
                s0 = if f0 { (s0 << 16) | w0 } else { s0 };
                s1 = if f1 { (s1 << 16) | w1 } else { s1 };
                s2 = if f2 { (s2 << 16) | w2 } else { s2 };
                s3 = if f3 { (s3 << 16) | w3 } else { s3 };
                bpos += 2 * (c3 + u32::from(f3)) as usize;
            } else {
                refill_scalar(stream, &mut bpos, &mut s0)?;
                refill_scalar(stream, &mut bpos, &mut s1)?;
                refill_scalar(stream, &mut bpos, &mut s2)?;
                refill_scalar(stream, &mut bpos, &mut s3)?;
            }
        }

        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let mut states = [s0, s1, s2, s3];
            for (lane, dst) in rem.iter_mut().enumerate() {
                let st = &mut states[lane];
                let r = *st & PROB_MASK;
                let e = lut[r as usize];
                *dst = e as u8;
                *st = ((e >> 20) + 1) * (*st >> PROB_BITS) + (r - ((e >> 8) & PROB_MASK));
                refill_scalar(stream, &mut bpos, st)?;
            }
            [s0, s1, s2, s3] = states;
        }
        done = next_end;
    }

    if bpos != stream.len() {
        return Err("rans trailing");
    }
    if s0 != RANS_L || s1 != RANS_L || s2 != RANS_L || s3 != RANS_L {
        return Err("rans final state");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_roundtrip_and_trailing() {
        let enc = encode_rans4(&[]);
        assert!(enc.is_empty());
        assert_eq!(decode_rans4(&enc, 0).unwrap(), Vec::<u8>::new());
        assert!(decode_rans4(&[0], 0).is_err());
    }

    #[test]
    fn single_symbol_fast_path() {
        let data = vec![0xABu8; 10_000];
        let enc = encode_rans4(&data);
        // 32-byte mask + 2-byte varint for 4096, 0 state/payload bytes.
        assert_eq!(enc.len(), 34);
        assert_eq!(decode_rans4(&enc, data.len()).unwrap(), data);

        // Trailing byte must be rejected.
        let mut bad = enc.clone();
        bad.push(0);
        assert!(decode_rans4(&bad, data.len()).is_err());
    }

    #[test]
    fn tail_lengths_1_to_17_and_all_256_symbols() {
        for len in 1..=17usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let enc = encode_rans4(&data);
            let dec = decode_rans4(&enc, len).unwrap();
            assert_eq!(dec, data, "len={len}");
        }

        // All 256 distinct byte values repeated with skewed distribution.
        let mut skewed = Vec::new();
        for s in 0..=255u8 {
            let reps = if s < 4 { 400 } else { 1 + (s as usize % 5) };
            for _ in 0..reps {
                skewed.push(s);
            }
        }
        let enc = encode_rans4(&skewed);
        assert!(enc.len() < skewed.len());
        let dec = decode_rans4(&enc, skewed.len()).unwrap();
        assert_eq!(dec, skewed);
    }

    #[test]
    fn rejects_corrupted_final_state_and_truncation() {
        let mut data = Vec::with_capacity(4096);
        let mut x = 0x1234_5678u32;
        for _ in 0..4096 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push(((x >> 24) & 0x1F) as u8);
        }
        let enc = encode_rans4(&data);
        assert_eq!(decode_rans4(&enc, data.len()).unwrap(), data);

        // Corrupt last payload byte -> fails final state check.
        let mut bad_state = enc.clone();
        let last = bad_state.len() - 1;
        bad_state[last] ^= 0x01;
        assert!(decode_rans4(&bad_state, data.len()).is_err());

        // Truncate payload -> fails EOF or alignment check.
        assert!(decode_rans4(&enc[..enc.len() - 2], data.len()).is_err());
        assert!(decode_rans4(&enc[..enc.len() - 1], data.len()).is_err());

        // Extra trailing 2 bytes -> fails trailing check.
        let mut extra = enc.clone();
        extra.extend_from_slice(&[0, 0]);
        assert!(decode_rans4(&extra, data.len()).is_err());

        // Reject out_len > MAX_ELEMS.
        assert!(decode_rans4(&enc, MAX_ELEMS + 1).is_err());
    }
}
