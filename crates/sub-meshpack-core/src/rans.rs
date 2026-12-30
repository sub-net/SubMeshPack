//! Recoil decoder-adaptive parallel rANS byte codec (`#![no_std]` + `alloc`, zero `unsafe`).
//!
//! Combines 16-bit-renorm 12-bit-precision rANS (`PROB_SCALE = 4096`, `RANS_L = 1 << 16`,
//! 44-bit exact reciprocal division LUT, 16 KiB L1d decode LUT) with Recoil split-point
//! recording at renormalization boundaries:
//! - Small streams (`S = 1`, default `< 16 KiB`) use 4-way interleaved branchless scalar rANS
//!   with zero split-table overhead.
//! - Multi-split streams (`S in 2..=16`, default `4` for `16..64 KiB`, `16` for `>= 64 KiB`)
//!   record compact renormalization-boundary split snapshots (`u16` high state + delta-coded
//!   word/symbol residuals, `<= 0.13%` typical overhead at 16 splits) over a single rANS
//!   bitstream so decoders dynamically merge splits into `1`, `2`, `4`, `8`, or `16` active
//!   lane groups (branchless 4-way ILP on single-core/`wasm32`, or Rayon multi-threaded
//!   4-way ILP per thread under `#[cfg(feature = "parallel")]`) with bit-for-bit identical
//!   output and deterministic split-boundary verification.

use crate::int_codec::MAX_ELEMS;
use alloc::vec;
use alloc::vec::Vec;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
const RANS_L: u32 = 1 << 16;
const MIN_SPLIT_STATE_HI: u16 = (RANS_L >> PROB_BITS) as u16; // 16
const MAX_SPLITS: usize = 16;

const AUTO_SPLIT_4_THRESHOLD: usize = 16 * 1024;
const AUTO_SPLIT_16_THRESHOLD: usize = 64 * 1024;
#[cfg(feature = "parallel")]
const PARALLEL_DECODE_THRESHOLD: usize = 16 * 1024;

/// Configuration for Recoil split-point recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoilConfig {
    /// Number of logical splits: `0` selects automatically by input length
    /// (`1` for `< 16 KiB`, `4` for `16..64 KiB`, `16` for `>= 64 KiB`);
    /// explicit values map to `1`, `4`, `8`, or `16`.
    pub num_splits: u8,
}

impl Default for RecoilConfig {
    fn default() -> Self {
        Self::auto()
    }
}

impl RecoilConfig {
    /// Auto-select split count based on stream length.
    #[inline]
    pub const fn auto() -> Self {
        Self { num_splits: 0 }
    }

    /// Explicitly configure the target split count (`1`, `4`, `8`, or `16`; `0` = auto).
    #[inline]
    pub const fn splits(num_splits: u8) -> Self {
        Self { num_splits }
    }

    /// Resolve the effective target split count (`1`, `4`, `8`, or `16`) for `data_len`.
    #[inline]
    pub const fn effective_splits(self, data_len: usize) -> usize {
        if self.num_splits == 0 {
            if data_len < AUTO_SPLIT_4_THRESHOLD {
                1
            } else if data_len < AUTO_SPLIT_16_THRESHOLD {
                4
            } else {
                16
            }
        } else {
            match self.num_splits {
                1 => 1,
                2..=4 => 4,
                5..=8 => 8,
                _ => 16,
            }
        }
    }
}

/// Metadata inspected from an encoded Recoil rANS header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoilInfo {
    /// Number of logical chunks encoded in the stream (`0` for empty, `1` for single-chunk/4-way
    /// or single-symbol, `2..=16` for Recoil multi-split).
    pub num_splits: u8,
    /// Exact byte size of the Recoil split table (`0` when `num_splits <= 1`).
    pub split_table_bytes: usize,
}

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

#[inline]
fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn unzigzag_u64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

#[inline]
fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_uvarint(src: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= src.len() {
            return Err("rans hdr");
        }
        let b = src[*pos];
        *pos += 1;
        if shift > 0 && b == 0 {
            return Err("rans varint");
        }
        if shift == 56 {
            if (b & 0x80) != 0 {
                return Err("rans varint");
            }
            v |= u64::from(b) << shift;
            return Ok(v);
        }
        v |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
    }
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

fn write_freq_header(freq: &[u32; 256], single_sym: Option<u8>, data_len: usize) -> Vec<u8> {
    let mut mask = [0u8; 32];
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            mask[s >> 3] |= 1u8 << (s & 7);
        }
    }

    let mut out = Vec::with_capacity(if single_sym.is_some() {
        34
    } else {
        160 + data_len
    });
    out.extend_from_slice(&mask);
    for &f in freq {
        if f != 0 {
            if f < 128 {
                out.push(f as u8);
            } else {
                out.push(((f & 0x7F) | 0x80) as u8);
                out.push((f >> 7) as u8);
            }
        }
    }
    out
}

fn build_cum(freq: &[u32; 256]) -> [u32; 256] {
    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for (c, &f) in cum.iter_mut().zip(freq.iter()) {
        *c = acc;
        acc += f;
    }
    cum
}

fn encode_mode_rans4(data: &[u8], freq: &[u32; 256], cum: &[u32; 256], out: &mut Vec<u8>) {
    out.push(0); // mode = 0 (4-way interleaved single chunk)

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
}

/// Encode a byte slice using Recoil decoder-adaptive rANS with the given `RecoilConfig`.
pub fn encode_rans_recoil(data: &[u8], cfg: RecoilConfig) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let freq = normalize_counts(&counts);

    let mut single_sym = None;
    for (s, &f) in freq.iter().enumerate() {
        if f == PROB_SCALE {
            single_sym = Some(s as u8);
            break;
        }
    }

    let mut out = write_freq_header(&freq, single_sym, data.len());
    if single_sym.is_some() {
        return out;
    }

    let cum = build_cum(&freq);
    let target_splits = cfg.effective_splits(data.len()).min(MAX_SPLITS);

    if target_splits <= 1 || data.len() < 8 {
        encode_mode_rans4(data, &freq, &cum, &mut out);
        return out;
    }

    // Single-lane rANS backwards pass recording renormalization-boundary split snapshots.
    // Right when `(x >> 20) >= w` fires at symbol `i`, pushing `lo = x as u16` at `idx_rev`
    // and shifting `x >>= 16`, the full 32-bit state right before decoding symbol `i + 1` is
    // `(u32::from(x_hi) << 16) | u32::from(lo)`, and the forward word cursor right before
    // symbol `i + 1` is `total_words - idx_rev`.
    let out_len = data.len();
    let mut x = RANS_L;
    let mut words_rev: Vec<u16> = Vec::with_capacity(out_len / 2 + 16);
    // Recorded in reverse symbol order: (sym_pos, state_hi_u16, idx_rev).
    let mut splits_rev: [(usize, u16, usize); MAX_SPLITS] = [(0, 0, 0); MAX_SPLITS];
    let mut n_recorded = 0usize;
    let mut next_k = target_splits - 1;
    let mut last_sym = out_len;

    for (i, &sym_u8) in data.iter().enumerate().rev() {
        let sym = sym_u8 as usize;
        let w = freq[sym];
        if (x >> (32 - PROB_BITS)) >= w {
            let idx_rev = words_rev.len();
            words_rev.push(x as u16);
            x >>= 16;

            if next_k >= 1 {
                let sym_pos = i + 1;
                let target_sym = ((out_len as u64 * next_k as u64) / target_splits as u64) as usize;
                if sym_pos <= target_sym && sym_pos > 0 && sym_pos < last_sym {
                    splits_rev[n_recorded] = (sym_pos, x as u16, idx_rev);
                    n_recorded += 1;
                    last_sym = sym_pos;
                    next_k -= 1;
                    while next_k >= 1
                        && (((out_len as u64 * next_k as u64) / target_splits as u64) as usize)
                            >= sym_pos
                    {
                        next_k -= 1;
                    }
                }
            }
        }
        let q = rans_div(x, w);
        x = x + q * (PROB_SCALE - w) + cum[sym];
    }

    if n_recorded == 0 {
        // Ultra-low-entropy stream with no internal renorm boundary: fall back to 4-way mode.
        encode_mode_rans4(data, &freq, &cum, &mut out);
        return out;
    }

    let actual_splits = n_recorded + 1;
    let total_words = words_rev.len();
    let avg_word_step = (total_words / actual_splits) as u64;

    out.push(actual_splits as u8);
    out.extend_from_slice(&x.to_le_bytes());
    write_uvarint(&mut out, avg_word_step);

    let mut prev_word_off = 0usize;
    for k in 1..actual_splits {
        let (sym_pos, state_hi, idx_rev) = splits_rev[n_recorded - k];
        let word_off = total_words - idx_rev;
        let word_delta = (word_off - prev_word_off) as i64;
        let word_resid = word_delta - avg_word_step as i64;
        prev_word_off = word_off;

        let nominal_sym = ((out_len as u64 * k as u64) / actual_splits as u64) as i64;
        let sym_resid = sym_pos as i64 - nominal_sym;

        let word_zz = zigzag_i64(word_resid);
        let word_code = if word_zz < 31 { word_zz as u8 } else { 31 };
        let sym_code = if (-6..=0).contains(&sym_resid) {
            (-sym_resid) as u8
        } else {
            7
        };

        out.extend_from_slice(&state_hi.to_le_bytes());
        out.push((word_code << 3) | sym_code);
        if word_code == 31 {
            write_uvarint(&mut out, word_zz);
        }
        if sym_code == 7 {
            write_uvarint(&mut out, zigzag_i64(sym_resid));
        }
    }

    out.reserve(total_words * 2);
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Encode using default auto Recoil split configuration.
#[inline]
pub fn encode_rans4(data: &[u8]) -> Vec<u8> {
    encode_rans_recoil(data, RecoilConfig::auto())
}

/// Encode using default auto Recoil split configuration.
#[inline]
pub fn encode(data: &[u8]) -> Vec<u8> {
    encode_rans_recoil(data, RecoilConfig::auto())
}

struct ParsedHeader {
    freq: [u32; 256],
    max_freq: u32,
    single_sym: Option<u8>,
    pos: usize,
}

fn parse_freq_header(input: &[u8]) -> Result<ParsedHeader, &'static str> {
    if input.len() < 32 {
        return Err("rans hdr");
    }

    let mut freq = [0u32; 256];
    let mut pos = 32usize;
    let mut sum = 0u32;
    let mut max_freq = 0u32;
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
                if f > max_freq {
                    max_freq = f;
                }
                if f == PROB_SCALE {
                    single_sym = Some(sym as u8);
                }
            }
        }
    }

    if sum != PROB_SCALE {
        return Err("rans scale");
    }

    Ok(ParsedHeader {
        freq,
        max_freq,
        single_sym,
        pos,
    })
}

fn build_decode_lut(freq: &[u32; 256]) -> [u32; PROB_SCALE as usize] {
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
    lut
}

/// Conservative upper bound on decodable symbols from `total_words` u16 words + `initial_lanes`
/// states for a non-single-symbol distribution with maximum frequency `max_freq < PROB_SCALE`.
/// Rejects truncated `out_len` bombs before allocating large output buffers.
fn check_entropy_len_bound(
    out_len: usize,
    total_words: usize,
    initial_lanes: u64,
    max_freq: u32,
) -> Result<(), &'static str> {
    let d = u64::from(PROB_SCALE - max_freq); // >= 1 since single_sym already handled
    // 16 / log2(4096 / (4096 - d)) <= 45_500 / d (exact at d=1 is 45_426.11).
    let max_syms_per_word = 45_500u64.div_ceil(d);
    let cap = (total_words as u64)
        .saturating_add(initial_lanes)
        .saturating_mul(max_syms_per_word);
    if (out_len as u64) > cap {
        return Err("rans eof");
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct SplitPoint {
    sym: usize,
    bpos: usize,
    state: u32,
}

struct ParsedRecoil<'a> {
    num_splits: usize,
    split_table_bytes: usize,
    splits: [SplitPoint; MAX_SPLITS + 1],
    stream: &'a [u8],
}

fn parse_recoil_table<'a>(
    input: &'a [u8],
    mut pos: usize,
    num_splits: usize,
    out_len: usize,
) -> Result<ParsedRecoil<'a>, &'static str> {
    if !(2..=MAX_SPLITS).contains(&num_splits) {
        return Err("rans mode");
    }
    let state0_end = pos.checked_add(4).ok_or("rans hdr")?;
    if state0_end > input.len() {
        return Err("rans state");
    }
    let state_0 = u32::from_le_bytes(input[pos..state0_end].try_into().unwrap());
    if state_0 < RANS_L {
        return Err("rans state");
    }
    pos = state0_end;

    let table_start = pos;
    let avg_word_step = read_uvarint(input, &mut pos)?;
    if avg_word_step > (input.len() as u64) {
        return Err("rans split word");
    }

    let mut raw_hi = [0u16; MAX_SPLITS];
    let mut word_offs = [0usize; MAX_SPLITS];
    let mut sym_offs = [0usize; MAX_SPLITS];

    let mut prev_word = 0usize;
    let mut prev_sym = 0usize;

    for k in 1..num_splits {
        let entry_end = pos.checked_add(3).ok_or("rans hdr")?;
        if entry_end > input.len() {
            return Err("rans split hdr");
        }
        let state_hi = u16::from_le_bytes([input[pos], input[pos + 1]]);
        if state_hi < MIN_SPLIT_STATE_HI {
            return Err("rans split state");
        }
        let meta = input[pos + 2];
        pos = entry_end;

        let word_code = meta >> 3;
        let sym_code = meta & 0x07;

        let word_zz = if word_code < 31 {
            u64::from(word_code)
        } else {
            let v = read_uvarint(input, &mut pos)?;
            if v < 31 {
                return Err("rans varint");
            }
            v
        };
        let word_resid = unzigzag_u64(word_zz);
        let word_delta = (avg_word_step as i64)
            .checked_add(word_resid)
            .ok_or("rans split word")?;
        if word_delta < 1 {
            return Err("rans split word");
        }
        let word_delta_u = usize::try_from(word_delta).map_err(|_| "rans split word")?;
        let word_off = prev_word
            .checked_add(word_delta_u)
            .ok_or("rans split word")?;

        let sym_resid = if sym_code < 7 {
            -i64::from(sym_code)
        } else {
            let r = unzigzag_u64(read_uvarint(input, &mut pos)?);
            if (-6..=0).contains(&r) {
                return Err("rans varint");
            }
            r
        };
        let nominal_sym = ((out_len as u64 * k as u64) / num_splits as u64) as i64;
        let sym_i = nominal_sym
            .checked_add(sym_resid)
            .ok_or("rans split sym")?;
        if sym_i <= prev_sym as i64 || sym_i >= out_len as i64 {
            return Err("rans split sym");
        }
        let sym_off = usize::try_from(sym_i).map_err(|_| "rans split sym")?;

        raw_hi[k] = state_hi;
        word_offs[k] = word_off;
        sym_offs[k] = sym_off;
        prev_word = word_off;
        prev_sym = sym_off;
    }

    let split_table_bytes = pos - table_start;
    let stream = &input[pos..];
    if (stream.len() & 1) != 0 {
        return Err("rans stream align");
    }
    let total_words = stream.len() >> 1;
    if prev_word > total_words {
        return Err("rans split word");
    }

    let mut splits = [SplitPoint::default(); MAX_SPLITS + 1];
    splits[0] = SplitPoint {
        sym: 0,
        bpos: 0,
        state: state_0,
    };
    for k in 1..num_splits {
        let woff = word_offs[k];
        // Guaranteed `1 <= woff <= total_words`.
        let lo_byte = (woff - 1) << 1;
        let lo = u16::from_le_bytes([stream[lo_byte], stream[lo_byte + 1]]);
        let full_state = (u32::from(raw_hi[k]) << 16) | u32::from(lo);
        splits[k] = SplitPoint {
            sym: sym_offs[k],
            bpos: woff << 1,
            state: full_state,
        };
    }
    splits[num_splits] = SplitPoint {
        sym: out_len,
        bpos: stream.len(),
        state: RANS_L,
    };

    Ok(ParsedRecoil {
        num_splits,
        split_table_bytes,
        splits,
        stream,
    })
}

/// Inspect the Recoil header metadata of an encoded stream without decoding symbols.
pub fn inspect_recoil(src: &[u8], out_len: usize) -> Result<RecoilInfo, &'static str> {
    if out_len > MAX_ELEMS {
        return Err("rans out_len");
    }
    if out_len == 0 {
        if !src.is_empty() {
            return Err("rans trailing");
        }
        return Ok(RecoilInfo {
            num_splits: 0,
            split_table_bytes: 0,
        });
    }
    let hdr = parse_freq_header(src)?;
    if hdr.single_sym.is_some() {
        if hdr.pos != src.len() {
            return Err("rans trailing");
        }
        return Ok(RecoilInfo {
            num_splits: 1,
            split_table_bytes: 0,
        });
    }
    if hdr.pos >= src.len() {
        return Err("rans hdr");
    }
    let mode = src[hdr.pos];
    let body_pos = hdr.pos + 1;
    if mode == 0 {
        let states_end = body_pos.checked_add(16).ok_or("rans hdr")?;
        if states_end > src.len() {
            return Err("rans state");
        }
        if ((src.len() - states_end) & 1) != 0 {
            return Err("rans stream align");
        }
        return Ok(RecoilInfo {
            num_splits: 1,
            split_table_bytes: 0,
        });
    }
    let parsed = parse_recoil_table(src, body_pos, usize::from(mode), out_len)?;
    Ok(RecoilInfo {
        num_splits: parsed.num_splits as u8,
        split_table_bytes: parsed.split_table_bytes,
    })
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

#[inline(always)]
fn refill_bounded(
    stream: &[u8],
    end_bpos: usize,
    bpos: &mut usize,
    s: &mut u32,
) -> Result<(), &'static str> {
    if *s < RANS_L {
        let next = bpos.checked_add(2).ok_or("rans eof")?;
        if next > end_bpos {
            return Err("rans eof");
        }
        let w = u16::from_le_bytes([stream[*bpos], stream[*bpos + 1]]);
        *s = (*s << 16) | u32::from(w);
        *bpos = next;
    }
    Ok(())
}

/// Decode Mode 0 (4-way interleaved single-chunk rANS).
fn decode_mode_rans4(
    input: &[u8],
    pos: usize,
    out_len: usize,
    lut: &[u32; PROB_SCALE as usize],
) -> Result<Vec<u8>, &'static str> {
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

#[derive(Clone, Copy)]
struct LaneState {
    cur_split: usize,
    end_split: usize,
    state: u32,
    bpos: usize,
    end_bpos: usize,
    rem_syms: usize,
    out_pos: usize,
}

impl LaneState {
    #[inline]
    fn new(splits: &[SplitPoint; MAX_SPLITS + 1], start_split: usize, end_split: usize) -> Self {
        let sp = splits[start_split];
        let next = splits[start_split + 1];
        Self {
            cur_split: start_split,
            end_split,
            state: sp.state,
            bpos: sp.bpos,
            end_bpos: next.bpos,
            rem_syms: next.sym - sp.sym,
            out_pos: 0,
        }
    }

    #[inline]
    fn drain_current_split(
        &mut self,
        stream: &[u8],
        lut: &[u32; PROB_SCALE as usize],
        out: &mut [u8],
    ) -> Result<(), &'static str> {
        let mut s = self.state;
        let mut bpos = self.bpos;
        let end_bpos = self.end_bpos;
        let mut rem = self.rem_syms;
        let mut opos = self.out_pos;

        while rem > 0 {
            let safe = rem.min((end_bpos.saturating_sub(bpos)) >> 1);
            if safe > 0 {
                for dst in &mut out[opos..opos + safe] {
                    let r = s & PROB_MASK;
                    let e = lut[r as usize];
                    *dst = e as u8;
                    s = ((e >> 20) + 1) * (s >> PROB_BITS) + (r - ((e >> 8) & PROB_MASK));
                    let f = s < RANS_L;
                    let w = u32::from(u16::from_le_bytes([stream[bpos], stream[bpos + 1]]));
                    s = if f { (s << 16) | w } else { s };
                    bpos += usize::from(f) << 1;
                }
                opos += safe;
                rem -= safe;
            } else {
                for dst in &mut out[opos..opos + rem] {
                    let r = s & PROB_MASK;
                    let e = lut[r as usize];
                    *dst = e as u8;
                    s = ((e >> 20) + 1) * (s >> PROB_BITS) + (r - ((e >> 8) & PROB_MASK));
                    refill_bounded(stream, end_bpos, &mut bpos, &mut s)?;
                }
                opos += rem;
                rem = 0;
            }
        }

        self.state = s;
        self.bpos = bpos;
        self.rem_syms = 0;
        self.out_pos = opos;
        Ok(())
    }

    #[inline]
    fn check_and_advance(
        &mut self,
        splits: &[SplitPoint; MAX_SPLITS + 1],
    ) -> Result<(), &'static str> {
        let next = self.cur_split + 1;
        let target = splits[next];
        if self.state != target.state || self.bpos != target.bpos {
            return Err("rans split mismatch");
        }
        self.cur_split = next;
        if next < self.end_split {
            let after = splits[next + 1];
            self.end_bpos = after.bpos;
            self.rem_syms = after.sym - target.sym;
        }
        Ok(())
    }

    fn finish_remaining(
        &mut self,
        stream: &[u8],
        lut: &[u32; PROB_SCALE as usize],
        splits: &[SplitPoint; MAX_SPLITS + 1],
        out: &mut [u8],
    ) -> Result<(), &'static str> {
        while self.cur_split < self.end_split {
            self.drain_current_split(stream, lut, out)?;
            self.check_and_advance(splits)?;
        }
        Ok(())
    }
}

fn decode_1way_group(
    stream: &[u8],
    lut: &[u32; PROB_SCALE as usize],
    splits: &[SplitPoint; MAX_SPLITS + 1],
    start_split: usize,
    end_split: usize,
    out: &mut [u8],
) -> Result<(), &'static str> {
    let mut lane = LaneState::new(splits, start_split, end_split);
    lane.finish_remaining(stream, lut, splits, out)
}

fn decode_2way_groups(
    stream: &[u8],
    lut: &[u32; PROB_SCALE as usize],
    splits: &[SplitPoint; MAX_SPLITS + 1],
    ranges: [(usize, usize); 2],
    out0: &mut [u8],
    out1: &mut [u8],
) -> Result<(), &'static str> {
    let mut l0 = LaneState::new(splits, ranges[0].0, ranges[0].1);
    let mut l1 = LaneState::new(splits, ranges[1].0, ranges[1].1);

    while l0.cur_split < l0.end_split && l1.cur_split < l1.end_split {
        let safe = l0
            .rem_syms
            .min(l1.rem_syms)
            .min((l0.end_bpos.saturating_sub(l0.bpos)) >> 1)
            .min((l1.end_bpos.saturating_sub(l1.bpos)) >> 1);

        if safe > 0 {
            let (mut s0, mut b0) = (l0.state, l0.bpos);
            let (mut s1, mut b1) = (l1.state, l1.bpos);
            let dst0 = &mut out0[l0.out_pos..l0.out_pos + safe];
            let dst1 = &mut out1[l1.out_pos..l1.out_pos + safe];
            for (d0, d1) in dst0.iter_mut().zip(dst1.iter_mut()) {
                let r0 = s0 & PROB_MASK;
                let r1 = s1 & PROB_MASK;
                let e0 = lut[r0 as usize];
                let e1 = lut[r1 as usize];
                *d0 = e0 as u8;
                *d1 = e1 as u8;
                s0 = ((e0 >> 20) + 1) * (s0 >> PROB_BITS) + (r0 - ((e0 >> 8) & PROB_MASK));
                s1 = ((e1 >> 20) + 1) * (s1 >> PROB_BITS) + (r1 - ((e1 >> 8) & PROB_MASK));

                let f0 = s0 < RANS_L;
                let f1 = s1 < RANS_L;
                let w0 = u32::from(u16::from_le_bytes([stream[b0], stream[b0 + 1]]));
                let w1 = u32::from(u16::from_le_bytes([stream[b1], stream[b1 + 1]]));
                s0 = if f0 { (s0 << 16) | w0 } else { s0 };
                s1 = if f1 { (s1 << 16) | w1 } else { s1 };
                b0 += usize::from(f0) << 1;
                b1 += usize::from(f1) << 1;
            }
            l0.state = s0;
            l0.bpos = b0;
            l0.rem_syms -= safe;
            l0.out_pos += safe;
            l1.state = s1;
            l1.bpos = b1;
            l1.rem_syms -= safe;
            l1.out_pos += safe;
        } else {
            if l0.rem_syms > 0 && l0.bpos + 2 > l0.end_bpos {
                l0.drain_current_split(stream, lut, out0)?;
            }
            if l1.rem_syms > 0 && l1.bpos + 2 > l1.end_bpos {
                l1.drain_current_split(stream, lut, out1)?;
            }
        }

        if l0.rem_syms == 0 {
            l0.check_and_advance(splits)?;
        }
        if l1.rem_syms == 0 {
            l1.check_and_advance(splits)?;
        }
    }

    l0.finish_remaining(stream, lut, splits, out0)?;
    l1.finish_remaining(stream, lut, splits, out1)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_4way_groups(
    stream: &[u8],
    lut: &[u32; PROB_SCALE as usize],
    splits: &[SplitPoint; MAX_SPLITS + 1],
    ranges: [(usize, usize); 4],
    out0: &mut [u8],
    out1: &mut [u8],
    out2: &mut [u8],
    out3: &mut [u8],
) -> Result<(), &'static str> {
    let mut l0 = LaneState::new(splits, ranges[0].0, ranges[0].1);
    let mut l1 = LaneState::new(splits, ranges[1].0, ranges[1].1);
    let mut l2 = LaneState::new(splits, ranges[2].0, ranges[2].1);
    let mut l3 = LaneState::new(splits, ranges[3].0, ranges[3].1);

    while l0.cur_split < l0.end_split
        && l1.cur_split < l1.end_split
        && l2.cur_split < l2.end_split
        && l3.cur_split < l3.end_split
    {
        let safe = l0
            .rem_syms
            .min(l1.rem_syms)
            .min(l2.rem_syms)
            .min(l3.rem_syms)
            .min((l0.end_bpos.saturating_sub(l0.bpos)) >> 1)
            .min((l1.end_bpos.saturating_sub(l1.bpos)) >> 1)
            .min((l2.end_bpos.saturating_sub(l2.bpos)) >> 1)
            .min((l3.end_bpos.saturating_sub(l3.bpos)) >> 1);

        if safe > 0 {
            let (mut s0, mut b0) = (l0.state, l0.bpos);
            let (mut s1, mut b1) = (l1.state, l1.bpos);
            let (mut s2, mut b2) = (l2.state, l2.bpos);
            let (mut s3, mut b3) = (l3.state, l3.bpos);

            let dst0 = &mut out0[l0.out_pos..l0.out_pos + safe];
            let dst1 = &mut out1[l1.out_pos..l1.out_pos + safe];
            let dst2 = &mut out2[l2.out_pos..l2.out_pos + safe];
            let dst3 = &mut out3[l3.out_pos..l3.out_pos + safe];

            for (((d0, d1), d2), d3) in dst0
                .iter_mut()
                .zip(dst1.iter_mut())
                .zip(dst2.iter_mut())
                .zip(dst3.iter_mut())
            {
                let r0 = s0 & PROB_MASK;
                let r1 = s1 & PROB_MASK;
                let r2 = s2 & PROB_MASK;
                let r3 = s3 & PROB_MASK;
                let e0 = lut[r0 as usize];
                let e1 = lut[r1 as usize];
                let e2 = lut[r2 as usize];
                let e3 = lut[r3 as usize];
                *d0 = e0 as u8;
                *d1 = e1 as u8;
                *d2 = e2 as u8;
                *d3 = e3 as u8;
                s0 = ((e0 >> 20) + 1) * (s0 >> PROB_BITS) + (r0 - ((e0 >> 8) & PROB_MASK));
                s1 = ((e1 >> 20) + 1) * (s1 >> PROB_BITS) + (r1 - ((e1 >> 8) & PROB_MASK));
                s2 = ((e2 >> 20) + 1) * (s2 >> PROB_BITS) + (r2 - ((e2 >> 8) & PROB_MASK));
                s3 = ((e3 >> 20) + 1) * (s3 >> PROB_BITS) + (r3 - ((e3 >> 8) & PROB_MASK));

                let f0 = s0 < RANS_L;
                let f1 = s1 < RANS_L;
                let f2 = s2 < RANS_L;
                let f3 = s3 < RANS_L;
                let w0 = u32::from(u16::from_le_bytes([stream[b0], stream[b0 + 1]]));
                let w1 = u32::from(u16::from_le_bytes([stream[b1], stream[b1 + 1]]));
                let w2 = u32::from(u16::from_le_bytes([stream[b2], stream[b2 + 1]]));
                let w3 = u32::from(u16::from_le_bytes([stream[b3], stream[b3 + 1]]));
                s0 = if f0 { (s0 << 16) | w0 } else { s0 };
                s1 = if f1 { (s1 << 16) | w1 } else { s1 };
                s2 = if f2 { (s2 << 16) | w2 } else { s2 };
                s3 = if f3 { (s3 << 16) | w3 } else { s3 };
                b0 += usize::from(f0) << 1;
                b1 += usize::from(f1) << 1;
                b2 += usize::from(f2) << 1;
                b3 += usize::from(f3) << 1;
            }

            l0.state = s0;
            l0.bpos = b0;
            l0.rem_syms -= safe;
            l0.out_pos += safe;
            l1.state = s1;
            l1.bpos = b1;
            l1.rem_syms -= safe;
            l1.out_pos += safe;
            l2.state = s2;
            l2.bpos = b2;
            l2.rem_syms -= safe;
            l2.out_pos += safe;
            l3.state = s3;
            l3.bpos = b3;
            l3.rem_syms -= safe;
            l3.out_pos += safe;
        } else {
            if l0.rem_syms > 0 && l0.bpos + 2 > l0.end_bpos {
                l0.drain_current_split(stream, lut, out0)?;
            }
            if l1.rem_syms > 0 && l1.bpos + 2 > l1.end_bpos {
                l1.drain_current_split(stream, lut, out1)?;
            }
            if l2.rem_syms > 0 && l2.bpos + 2 > l2.end_bpos {
                l2.drain_current_split(stream, lut, out2)?;
            }
            if l3.rem_syms > 0 && l3.bpos + 2 > l3.end_bpos {
                l3.drain_current_split(stream, lut, out3)?;
            }
        }

        if l0.rem_syms == 0 {
            l0.check_and_advance(splits)?;
        }
        if l1.rem_syms == 0 {
            l1.check_and_advance(splits)?;
        }
        if l2.rem_syms == 0 {
            l2.check_and_advance(splits)?;
        }
        if l3.rem_syms == 0 {
            l3.check_and_advance(splits)?;
        }
    }

    l0.finish_remaining(stream, lut, splits, out0)?;
    l1.finish_remaining(stream, lut, splits, out1)?;
    l2.finish_remaining(stream, lut, splits, out2)?;
    l3.finish_remaining(stream, lut, splits, out3)?;
    Ok(())
}

/// Decode merged lane groups `grp_start..grp_end` (out of `total_groups` groups partitioning
/// `0..num_splits`) serially into `out`, running batches of 4-way and 2-way branchless ILP.
#[allow(clippy::too_many_arguments)]
fn decode_group_range_serial(
    stream: &[u8],
    lut: &[u32; PROB_SCALE as usize],
    splits: &[SplitPoint; MAX_SPLITS + 1],
    num_splits: usize,
    total_groups: usize,
    grp_start: usize,
    grp_end: usize,
    mut out: &mut [u8],
) -> Result<(), &'static str> {
    let split_range = |g: usize| -> (usize, usize) {
        ((g * num_splits) / total_groups, ((g + 1) * num_splits) / total_groups)
    };

    let mut g = grp_start;
    while g + 4 <= grp_end {
        let r0 = split_range(g);
        let r1 = split_range(g + 1);
        let r2 = split_range(g + 2);
        let r3 = split_range(g + 3);
        let len0 = splits[r0.1].sym - splits[r0.0].sym;
        let len1 = splits[r1.1].sym - splits[r1.0].sym;
        let len2 = splits[r2.1].sym - splits[r2.0].sym;
        let len3 = splits[r3.1].sym - splits[r3.0].sym;
        let (o0, rest) = out.split_at_mut(len0);
        let (o1, rest) = rest.split_at_mut(len1);
        let (o2, rest) = rest.split_at_mut(len2);
        let (o3, rest) = rest.split_at_mut(len3);
        decode_4way_groups(stream, lut, splits, [r0, r1, r2, r3], o0, o1, o2, o3)?;
        out = rest;
        g += 4;
    }

    while g + 2 <= grp_end {
        let r0 = split_range(g);
        let r1 = split_range(g + 1);
        let len0 = splits[r0.1].sym - splits[r0.0].sym;
        let len1 = splits[r1.1].sym - splits[r1.0].sym;
        let (o0, rest) = out.split_at_mut(len0);
        let (o1, rest) = rest.split_at_mut(len1);
        decode_2way_groups(stream, lut, splits, [r0, r1], o0, o1)?;
        out = rest;
        g += 2;
    }

    if g < grp_end {
        let r0 = split_range(g);
        let len0 = splits[r0.1].sym - splits[r0.0].sym;
        let (o0, _) = out.split_at_mut(len0);
        decode_1way_group(stream, lut, splits, r0.0, r0.1, o0)?;
    }

    Ok(())
}

fn decode_recoil_internal(
    src: &[u8],
    out_len: usize,
    explicit_max_splits: Option<usize>,
) -> Result<Vec<u8>, &'static str> {
    if out_len > MAX_ELEMS {
        return Err("rans out_len");
    }
    if let Some(m) = explicit_max_splits {
        if m == 0 {
            return Err("rans splits");
        }
    }
    if out_len == 0 {
        if !src.is_empty() {
            return Err("rans trailing");
        }
        return Ok(Vec::new());
    }

    let hdr = parse_freq_header(src)?;
    if let Some(sym) = hdr.single_sym {
        if hdr.pos != src.len() {
            return Err("rans trailing");
        }
        return Ok(vec![sym; out_len]);
    }

    if hdr.pos >= src.len() {
        return Err("rans hdr");
    }
    let mode = src[hdr.pos];
    let body_pos = hdr.pos + 1;
    let lut = build_decode_lut(&hdr.freq);

    if mode == 0 {
        return decode_mode_rans4(src, body_pos, out_len, &lut);
    }

    let parsed = parse_recoil_table(src, body_pos, usize::from(mode), out_len)?;
    check_entropy_len_bound(out_len, parsed.stream.len() >> 1, 4, hdr.max_freq)?;

    let num_splits = parsed.num_splits;
    let active_groups = match explicit_max_splits {
        Some(m) => m.min(MAX_SPLITS).min(num_splits),
        None => {
            #[cfg(feature = "parallel")]
            {
                num_splits
            }
            #[cfg(not(feature = "parallel"))]
            {
                4usize.min(num_splits)
            }
        }
    };

    let mut out = vec![0u8; out_len];

    #[cfg(feature = "parallel")]
    {
        let n_threads = rayon::current_num_threads().max(1);
        if n_threads >= 2 && active_groups >= 2 && out_len >= PARALLEL_DECODE_THRESHOLD {
            use rayon::prelude::*;
            let num_tasks = n_threads.min(active_groups);
            let mut tasks: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(num_tasks);
            let mut rest = out.as_mut_slice();
            let mut prev_sym = 0usize;
            for t in 0..num_tasks {
                let grp_start = (t * active_groups) / num_tasks;
                let grp_end = ((t + 1) * active_groups) / num_tasks;
                let s_end = (grp_end * num_splits) / active_groups;
                let end_sym = parsed.splits[s_end].sym;
                let (head, tail) = rest.split_at_mut(end_sym - prev_sym);
                tasks.push((grp_start, grp_end, head));
                rest = tail;
                prev_sym = end_sym;
            }
            let stream = parsed.stream;
            let splits = &parsed.splits;
            tasks
                .into_par_iter()
                .try_for_each(|(grp_start, grp_end, slice)| {
                    decode_group_range_serial(
                        stream,
                        &lut,
                        splits,
                        num_splits,
                        active_groups,
                        grp_start,
                        grp_end,
                        slice,
                    )
                })?;
            return Ok(out);
        }
    }

    decode_group_range_serial(
        parsed.stream,
        &lut,
        &parsed.splits,
        num_splits,
        active_groups,
        0,
        active_groups,
        &mut out,
    )?;
    Ok(out)
}

/// Decode a Recoil rANS stream of exact output length `out_len`.
///
/// Automatically uses Rayon multi-threaded decoding across splits when compiled with
/// `#[cfg(feature = "parallel")]` on multi-split streams `>= 16 KiB`, and falls back to
/// branchless 4-way scalar ILP on single-core / `wasm32` / default `no_std` builds.
pub fn decode_rans_recoil(src: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    decode_recoil_internal(src, out_len, None)
}

/// Decode a Recoil rANS stream using an explicit active split/lane group count (`1..=16`).
///
/// Produces bit-for-bit identical output across all valid `max_splits` values from the same
/// encoded bitstream.
pub fn decode_rans_recoil_with_splits(
    src: &[u8],
    out_len: usize,
    max_splits: usize,
) -> Result<Vec<u8>, &'static str> {
    decode_recoil_internal(src, out_len, Some(max_splits))
}

/// Decode using default Recoil decoder strategy.
#[inline]
pub fn decode_rans4(src: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    decode_rans_recoil(src, out_len)
}

/// Decode using default Recoil decoder strategy.
#[inline]
pub fn decode(src: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    decode_rans_recoil(src, out_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_skewed(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut x = 0x9E37_79B9u32;
        for _ in 0..len {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = (x >> 16) & 0xFF;
            let sym = if r < 110 {
                0
            } else if r < 170 {
                1
            } else if r < 210 {
                2
            } else if r < 235 {
                3
            } else {
                (r & 0x3F) as u8
            };
            out.push(sym);
        }
        out
    }

    fn gen_uniform(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut x = 0x1234_5678u32;
        for _ in 0..len {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push((x >> 24) as u8);
        }
        out
    }

    #[test]
    fn empty_roundtrip_and_trailing() {
        let enc = encode_rans4(&[]);
        assert!(enc.is_empty());
        assert_eq!(decode_rans4(&enc, 0).unwrap(), Vec::<u8>::new());
        assert_eq!(
            decode_rans_recoil_with_splits(&enc, 0, 1).unwrap(),
            Vec::<u8>::new()
        );
        assert!(decode_rans4(&[0], 0).is_err());
        assert!(decode_rans_recoil_with_splits(&enc, 0, 0).is_err());
    }

    #[test]
    fn single_symbol_fast_path() {
        let data = vec![0xABu8; 10_000];
        let enc = encode_rans4(&data);
        // 32-byte mask + 2-byte varint for 4096, 0 state/payload bytes.
        assert_eq!(enc.len(), 34);
        for lanes in [1, 2, 4, 8, 16] {
            assert_eq!(
                decode_rans_recoil_with_splits(&enc, data.len(), lanes).unwrap(),
                data
            );
        }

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
            for lanes in [1, 2, 4, 8, 16] {
                let dec = decode_rans_recoil_with_splits(&enc, len, lanes).unwrap();
                assert_eq!(dec, data, "len={len} lanes={lanes}");
            }
        }

        // All 256 distinct byte values repeated with skewed distribution.
        let mut skewed = Vec::new();
        for s in 0..=255u8 {
            let reps = if s < 4 { 400 } else { 1 + (s as usize % 5) };
            for _ in 0..reps {
                skewed.push(s);
            }
        }
        let enc = encode_rans_recoil(&skewed, RecoilConfig::splits(8));
        assert!(enc.len() < skewed.len());
        for lanes in [1, 2, 4, 8, 16] {
            let dec = decode_rans_recoil_with_splits(&enc, skewed.len(), lanes).unwrap();
            assert_eq!(dec, skewed, "lanes={lanes}");
        }
    }

    #[test]
    fn recoil_equivalence_across_all_lane_counts_and_distributions() {
        let datasets: [(&str, Vec<u8>); 5] = [
            ("small_skewed", gen_skewed(512)),
            ("medium_uniform", gen_uniform(24 * 1024)),
            ("large_skewed_64k", gen_skewed(64 * 1024)),
            ("large_uniform_64k", gen_uniform(64 * 1024)),
            ("odd_large_skewed", gen_skewed(73_123)),
        ];

        for (label, data) in &datasets {
            for cfg in [
                RecoilConfig::auto(),
                RecoilConfig::splits(1),
                RecoilConfig::splits(4),
                RecoilConfig::splits(8),
                RecoilConfig::splits(16),
            ] {
                let enc = encode_rans_recoil(data, cfg);
                let baseline = decode_rans_recoil(&enc, data.len()).unwrap();
                assert_eq!(&baseline, data, "baseline mismatch on {label} cfg={cfg:?}");

                for active in [1usize, 2, 4, 8, 16] {
                    let dec = decode_rans_recoil_with_splits(&enc, data.len(), active).unwrap();
                    assert_eq!(
                        dec, baseline,
                        "lane mismatch on {label} cfg={cfg:?} active={active}"
                    );
                }
            }
        }
    }

    #[test]
    fn recoil_split_table_overhead_under_0_15_percent() {
        // Test on >= 64 KiB streams (uniform and realistic skewed).
        let uniform_64k = gen_uniform(64 * 1024);
        let enc_u_1 = encode_rans_recoil(&uniform_64k, RecoilConfig::splits(1));
        let enc_u_16 = encode_rans_recoil(&uniform_64k, RecoilConfig::splits(16));
        let info_u = inspect_recoil(&enc_u_16, uniform_64k.len()).unwrap();
        assert_eq!(info_u.num_splits, 16);

        let table_overhead_u = (info_u.split_table_bytes as f64) / (enc_u_16.len() as f64);
        let net_overhead_u =
            (enc_u_16.len().saturating_sub(enc_u_1.len()) as f64) / (enc_u_1.len() as f64);
        assert!(
            table_overhead_u <= 0.0015,
            "uniform 64K split table overhead {:.4}% > 0.15% ({} B / {} B)",
            table_overhead_u * 100.0,
            info_u.split_table_bytes,
            enc_u_16.len()
        );
        assert!(
            net_overhead_u <= 0.0015,
            "uniform 64K net overhead {:.4}% > 0.15%",
            net_overhead_u * 100.0
        );

        // Skewed 128 KiB stream (compresses to ~45 KiB, still >= 64 KiB raw input).
        let skewed_128k = gen_skewed(128 * 1024);
        let enc_s_1 = encode_rans_recoil(&skewed_128k, RecoilConfig::splits(1));
        let enc_s_16 = encode_rans_recoil(&skewed_128k, RecoilConfig::splits(16));
        let info_s = inspect_recoil(&enc_s_16, skewed_128k.len()).unwrap();
        assert_eq!(info_s.num_splits, 16);
        let table_overhead_s = (info_s.split_table_bytes as f64) / (enc_s_16.len() as f64);
        let net_overhead_s =
            (enc_s_16.len().saturating_sub(enc_s_1.len()) as f64) / (enc_s_1.len() as f64);
        assert!(
            table_overhead_s <= 0.0015,
            "skewed 128K split table overhead {:.4}% > 0.15% ({} B / {} B)",
            table_overhead_s * 100.0,
            info_s.split_table_bytes,
            enc_s_16.len()
        );
        assert!(
            net_overhead_s <= 0.0015,
            "skewed 128K net overhead {:.4}% > 0.15%",
            net_overhead_s * 100.0
        );

        // Skewed 64 KiB stream: split table overhead vs raw 64 KiB <= 0.15% and net vs S=1.
        let skewed_64k = gen_skewed(64 * 1024);
        let enc_s64 = encode_rans_recoil(&skewed_64k, RecoilConfig::auto());
        let info_s64 = inspect_recoil(&enc_s64, skewed_64k.len()).unwrap();
        assert_eq!(info_s64.num_splits, 16);
        let raw_ratio = (info_s64.split_table_bytes as f64) / (skewed_64k.len() as f64);
        assert!(
            raw_ratio <= 0.0015,
            "skewed 64K split table / raw {:.4}% > 0.15%",
            raw_ratio * 100.0
        );
    }

    #[test]
    fn ultra_low_entropy_graceful_split_fallback() {
        // 64 KiB of 0x00 with just one 0x01 byte -> very few renorms, must still round-trip.
        let mut data = vec![0u8; 64 * 1024];
        data[12345] = 1;
        let enc = encode_rans_recoil(&data, RecoilConfig::splits(16));
        for lanes in [1, 2, 4, 8, 16] {
            let dec = decode_rans_recoil_with_splits(&enc, data.len(), lanes).unwrap();
            assert_eq!(dec, data, "lanes={lanes}");
        }
    }

    #[test]
    fn rejects_corrupted_splits_truncation_and_bad_headers() {
        // 1) Mode 0 corruption checks.
        let small = gen_skewed(4096);
        let enc0 = encode_rans_recoil(&small, RecoilConfig::splits(1));
        assert_eq!(decode_rans_recoil(&enc0, small.len()).unwrap(), small);

        let mut bad_last = enc0.clone();
        *bad_last.last_mut().unwrap() ^= 0x01;
        assert!(decode_rans_recoil(&bad_last, small.len()).is_err());
        assert!(decode_rans_recoil(&enc0[..enc0.len() - 2], small.len()).is_err());
        assert!(decode_rans_recoil(&enc0[..enc0.len() - 1], small.len()).is_err());
        let mut extra = enc0.clone();
        extra.extend_from_slice(&[0, 0]);
        assert!(decode_rans_recoil(&extra, small.len()).is_err());
        assert!(decode_rans_recoil(&enc0, MAX_ELEMS + 1).is_err());

        // 2) Recoil multi-split corruption checks: every byte of the split table and mode byte.
        let large = gen_skewed(64 * 1024);
        let enc16 = encode_rans_recoil(&large, RecoilConfig::splits(16));
        let hdr = parse_freq_header(&enc16).unwrap();
        let mode_pos = hdr.pos;
        assert_eq!(enc16[mode_pos], 16);

        // Bad mode values (1, 17, 255).
        for bad_mode in [1u8, 17, 255] {
            let mut bad = enc16.clone();
            bad[mode_pos] = bad_mode;
            assert!(decode_rans_recoil(&bad, large.len()).is_err());
        }

        // Corrupt state_0 (< RANS_L or bit flip).
        let mut bad_s0 = enc16.clone();
        bad_s0[mode_pos + 1..mode_pos + 5].copy_from_slice(&100u32.to_le_bytes());
        assert!(decode_rans_recoil(&bad_s0, large.len()).is_err());

        // Flip bits inside split table (state_hi, word_resid, sym_resid) -> MUST fail across ALL
        // lane counts (1, 2, 4, 8, 16) without panicking!
        let info = inspect_recoil(&enc16, large.len()).unwrap();
        let table_start = mode_pos + 5;
        let table_end = table_start + info.split_table_bytes;
        for byte_idx in table_start..table_end {
            let mut corrupted = enc16.clone();
            corrupted[byte_idx] ^= 0x01;
            for lanes in [1, 2, 4, 8, 16] {
                assert!(
                    decode_rans_recoil_with_splits(&corrupted, large.len(), lanes).is_err(),
                    "corrupted split byte {byte_idx} unexpectedly accepted with lanes={lanes}"
                );
            }
        }

        // Truncated split table / truncated stream / misaligned stream / extra bytes.
        for cut in [
            mode_pos,
            table_start + 1,
            table_end - 1,
            enc16.len() - 3,
            enc16.len() - 2,
            enc16.len() - 1,
        ] {
            assert!(decode_rans_recoil(&enc16[..cut], large.len()).is_err());
        }
        let mut trailing = enc16.clone();
        trailing.extend_from_slice(&[0, 0]);
        assert!(decode_rans_recoil(&trailing, large.len()).is_err());

        // Huge out_len bomb with tiny stream must reject before allocating.
        assert!(decode_rans_recoil(&enc16, MAX_ELEMS).is_err());

        // Bad frequency table (sum != 4096, zero freq, bad varint).
        let mut bad_freq = vec![0u8; 33];
        bad_freq[0] = 1; // sym 0 present
        bad_freq[32] = 0; // freq 0 -> invalid
        assert!(decode_rans_recoil(&bad_freq, 16).is_err());

        bad_freq[32] = 100; // sum = 100 != 4096 -> invalid
        assert!(decode_rans_recoil(&bad_freq, 16).is_err());

        let mut non_canon_freq = vec![0u8; 34];
        non_canon_freq[0] = 1;
        non_canon_freq[32] = 0x80 | 5;
        non_canon_freq[33] = 0; // varint < 128 encoded in 2 bytes -> invalid
        assert!(decode_rans_recoil(&non_canon_freq, 16).is_err());
    }
}
