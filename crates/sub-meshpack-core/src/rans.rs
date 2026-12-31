//! Recoil decoder-adaptive parallel rANS byte codec (`#![no_std]` + `alloc`).
//!
//! Default builds (`not(feature = "simd")`) enforce `#![forbid(unsafe_code)]` with zero `unsafe`.
//! Enabling the optional `simd` feature adds runtime-detected x86_64 AVX2 8-lane and 16-lane
//! Recoil decode kernels (or compile-time AVX2 in `#![no_std]` builds with
//! `-C target-feature=+avx2`), falling back cleanly to the branchless 4-way scalar path on
//! non-AVX2 CPUs and on `wasm32` (where V8 scalar outperforms `simd128` due to the lack of a
//! hardware gather instruction).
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
//!   lane groups (branchless 4-way scalar ILP on default/`wasm32`, 8/16-way AVX2 under
//!   `feature = "simd"`, or Rayon multi-threaded decoding under `feature = "parallel"`) with
//!   bit-for-bit identical output and deterministic split-boundary verification.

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
/// Use the 4 KiB + 1 KiB compact LUT for Mode 0 streams below this output length to cut per-call
/// LUT setup cost on small streams while preserving single-lookup full-LUT throughput on large ones.
const COMPACT_LUT_THRESHOLD: usize = 4096;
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

/// Build byte histogram using `[u32; 256]` (1 KiB) with 2-way / 4-way accumulation on larger
/// inputs to avoid store-to-load forwarding stalls on skewed distributions.
#[inline]
fn count_bytes_u32(data: &[u8]) -> [u32; 256] {
    if data.len() < 1024 {
        let mut counts = [0u32; 256];
        for &b in data {
            counts[b as usize] += 1;
        }
        return counts;
    }
    if data.len() < 4096 {
        let mut c0 = [0u32; 256];
        let mut c1 = [0u32; 256];
        let chunks = data.chunks_exact(2);
        let rem = chunks.remainder();
        for ch in chunks {
            c0[ch[0] as usize] += 1;
            c1[ch[1] as usize] += 1;
        }
        for &b in rem {
            c0[b as usize] += 1;
        }
        for i in 0..256 {
            c0[i] += c1[i];
        }
        return c0;
    }
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let chunks = data.chunks_exact(4);
    let rem = chunks.remainder();
    for ch in chunks {
        c0[ch[0] as usize] += 1;
        c1[ch[1] as usize] += 1;
        c2[ch[2] as usize] += 1;
        c3[ch[3] as usize] += 1;
    }
    for &b in rem {
        c0[b as usize] += 1;
    }
    for i in 0..256 {
        c0[i] += c1[i] + c2[i] + c3[i];
    }
    c0
}

struct EncTables {
    /// Packed `(freq << 16) | cum` for every active symbol (`freq in 1..=4095`).
    fc: [u32; 256],
    /// Pre-serialized frequency header bytes (`32`-byte mask + 1-or-2-byte varints, max 544 B).
    hdr_buf: [u8; 544],
    hdr_len: usize,
    /// Active symbol indices in ascending order (`0..n_used`).
    used_syms: [u8; 256],
    n_used: usize,
}

/// Fused histogram normalization + frequency header serialization + `(freq, cum)` table build.
/// Returns `Ok(EncTables)` for multi-symbol inputs or `Err(header_vec)` for single-symbol fast path.
fn build_enc_tables(data: &[u8]) -> Result<EncTables, Vec<u8>> {
    let total = data.len() as u64;
    let mut hdr_buf = [0u8; 544];
    let mut used_syms = [0u8; 256];
    let mut n_used = 0usize;

    // For realistic inputs (`<= u32::MAX` bytes), use 1 KiB `[u32; 256]` histogram.
    if data.len() <= u32::MAX as usize {
        let counts = count_bytes_u32(data);
        for (byte_idx, mask_slot) in hdr_buf[..32].iter_mut().enumerate() {
            let base = byte_idx << 3;
            let mut m = 0u8;
            for bit in 0..8usize {
                let s = base | bit;
                if counts[s] != 0 {
                    m |= 1u8 << bit;
                    used_syms[n_used] = s as u8;
                    n_used += 1;
                }
            }
            *mask_slot = m;
        }

        if n_used == 1 {
            // 32-byte mask + 2-byte varint for PROB_SCALE (4096 = 0x80, 0x20).
            let mut out = Vec::with_capacity(34);
            out.extend_from_slice(&hdr_buf[..32]);
            out.push(0x80);
            out.push(0x20);
            return Err(out);
        }

        let mut fc = [0u32; 256];
        let mut hdr_len = 32usize;
        let mut end = 0u32;
        let mut cur = total >> 1;
        let rem = u64::from(PROB_SCALE - n_used as u32);
        let mut acc = 0u32;

        // Exact 64-bit mulhi reciprocal for `2 <= total <= 2^24` (matches `cur / total` bit-for-bit).
        if total <= (1u64 << 24) {
            let recip = (1u128 << 64).div_ceil(u128::from(total));
            for &sym_u8 in &used_syms[..n_used] {
                let s = sym_u8 as usize;
                cur += u64::from(counts[s]) * rem;
                let next = ((u128::from(cur) * recip) >> 64) as u32;
                let f = 1 + next - end;
                end = next;
                fc[s] = (f << 16) | acc;
                acc += f;
                if f < 128 {
                    hdr_buf[hdr_len] = f as u8;
                    hdr_len += 1;
                } else {
                    hdr_buf[hdr_len] = ((f & 0x7F) | 0x80) as u8;
                    hdr_buf[hdr_len + 1] = (f >> 7) as u8;
                    hdr_len += 2;
                }
            }
        } else {
            for &sym_u8 in &used_syms[..n_used] {
                let s = sym_u8 as usize;
                cur += u64::from(counts[s]) * rem;
                let next = (cur / total) as u32;
                let f = 1 + next - end;
                end = next;
                fc[s] = (f << 16) | acc;
                acc += f;
                if f < 128 {
                    hdr_buf[hdr_len] = f as u8;
                    hdr_len += 1;
                } else {
                    hdr_buf[hdr_len] = ((f & 0x7F) | 0x80) as u8;
                    hdr_buf[hdr_len + 1] = (f >> 7) as u8;
                    hdr_len += 2;
                }
            }
        }

        return Ok(EncTables {
            fc,
            hdr_buf,
            hdr_len,
            used_syms,
            n_used,
        });
    }

    // Fallback for > 4 GiB inputs (64-bit targets only).
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    for (byte_idx, mask_slot) in hdr_buf[..32].iter_mut().enumerate() {
        let base = byte_idx << 3;
        let mut m = 0u8;
        for bit in 0..8usize {
            let s = base | bit;
            if counts[s] != 0 {
                m |= 1u8 << bit;
                used_syms[n_used] = s as u8;
                n_used += 1;
            }
        }
        *mask_slot = m;
    }
    if n_used == 1 {
        let mut out = Vec::with_capacity(34);
        out.extend_from_slice(&hdr_buf[..32]);
        out.push(0x80);
        out.push(0x20);
        return Err(out);
    }
    let mut fc = [0u32; 256];
    let mut hdr_len = 32usize;
    let mut end = 0u32;
    let mut cur = total >> 1;
    let rem = u64::from(PROB_SCALE - n_used as u32);
    let mut acc = 0u32;
    for &sym_u8 in &used_syms[..n_used] {
        let s = sym_u8 as usize;
        cur += counts[s] * rem;
        let next = (cur / total) as u32;
        let f = 1 + next - end;
        end = next;
        fc[s] = (f << 16) | acc;
        acc += f;
        if f < 128 {
            hdr_buf[hdr_len] = f as u8;
            hdr_len += 1;
        } else {
            hdr_buf[hdr_len] = ((f & 0x7F) | 0x80) as u8;
            hdr_buf[hdr_len + 1] = (f >> 7) as u8;
            hdr_len += 2;
        }
    }
    Ok(EncTables {
        fc,
        hdr_buf,
        hdr_len,
        used_syms,
        n_used,
    })
}

#[inline]
fn build_enc_recip(tables: &EncTables) -> [u64; 256] {
    let mut recip = [0u64; 256];
    for &s in &tables.used_syms[..tables.n_used] {
        let w = (tables.fc[s as usize] >> 16) as usize;
        recip[s as usize] = RECIP_U64[w];
    }
    recip
}

#[inline]
fn write_words_rev_into(dst: &mut [u8], words_rev: &[u16]) {
    for (chunk, &w) in dst.chunks_exact_mut(2).zip(words_rev.iter().rev()) {
        let b = w.to_le_bytes();
        chunk[0] = b[0];
        chunk[1] = b[1];
    }
}

#[inline(always)]
fn encode_4way_chunk_global(
    blk: &[u8],
    fc: &[u32; 256],
    state: &mut [u32; 4],
    tmp: &mut [u16; 256],
    mut wpos: usize,
) -> usize {
    let [mut s0, mut s1, mut s2, mut s3] = *state;
    for ch in blk.rchunks_exact(4) {
        let e3 = fc[ch[3] as usize];
        let e2 = fc[ch[2] as usize];
        let e1 = fc[ch[1] as usize];
        let e0 = fc[ch[0] as usize];
        let (w3, c3) = (e3 >> 16, e3 & 0xFFFF);
        let (w2, c2) = (e2 >> 16, e2 & 0xFFFF);
        let (w1, c1) = (e1 >> 16, e1 & 0xFFFF);
        let (w0, c0) = (e0 >> 16, e0 & 0xFFFF);

        let r3 = (s3 >> (32 - PROB_BITS)) >= w3;
        tmp[wpos & 255] = s3 as u16;
        wpos += usize::from(r3);
        s3 = if r3 { s3 >> 16 } else { s3 };

        let r2 = (s2 >> (32 - PROB_BITS)) >= w2;
        tmp[wpos & 255] = s2 as u16;
        wpos += usize::from(r2);
        s2 = if r2 { s2 >> 16 } else { s2 };

        let r1 = (s1 >> (32 - PROB_BITS)) >= w1;
        tmp[wpos & 255] = s1 as u16;
        wpos += usize::from(r1);
        s1 = if r1 { s1 >> 16 } else { s1 };

        let r0 = (s0 >> (32 - PROB_BITS)) >= w0;
        tmp[wpos & 255] = s0 as u16;
        wpos += usize::from(r0);
        s0 = if r0 { s0 >> 16 } else { s0 };

        let q3 = rans_div(s3, w3);
        let q2 = rans_div(s2, w2);
        let q1 = rans_div(s1, w1);
        let q0 = rans_div(s0, w0);
        s3 = s3 + q3 * (PROB_SCALE - w3) + c3;
        s2 = s2 + q2 * (PROB_SCALE - w2) + c2;
        s1 = s1 + q1 * (PROB_SCALE - w1) + c1;
        s0 = s0 + q0 * (PROB_SCALE - w0) + c0;
    }
    *state = [s0, s1, s2, s3];
    wpos
}

#[inline(always)]
fn encode_4way_chunk_local(
    blk: &[u8],
    fc: &[u32; 256],
    recip: &[u64; 256],
    state: &mut [u32; 4],
    tmp: &mut [u16; 256],
) -> usize {
    let [mut s0, mut s1, mut s2, mut s3] = *state;
    let mut wpos = 0usize;
    for ch in blk.rchunks_exact(4) {
        let sym3 = ch[3] as usize;
        let sym2 = ch[2] as usize;
        let sym1 = ch[1] as usize;
        let sym0 = ch[0] as usize;
        let e3 = fc[sym3];
        let e2 = fc[sym2];
        let e1 = fc[sym1];
        let e0 = fc[sym0];
        let (w3, c3) = (e3 >> 16, e3 & 0xFFFF);
        let (w2, c2) = (e2 >> 16, e2 & 0xFFFF);
        let (w1, c1) = (e1 >> 16, e1 & 0xFFFF);
        let (w0, c0) = (e0 >> 16, e0 & 0xFFFF);

        let r3 = (s3 >> (32 - PROB_BITS)) >= w3;
        tmp[wpos & 255] = s3 as u16;
        wpos += usize::from(r3);
        s3 = if r3 { s3 >> 16 } else { s3 };

        let r2 = (s2 >> (32 - PROB_BITS)) >= w2;
        tmp[wpos & 255] = s2 as u16;
        wpos += usize::from(r2);
        s2 = if r2 { s2 >> 16 } else { s2 };

        let r1 = (s1 >> (32 - PROB_BITS)) >= w1;
        tmp[wpos & 255] = s1 as u16;
        wpos += usize::from(r1);
        s1 = if r1 { s1 >> 16 } else { s1 };

        let r0 = (s0 >> (32 - PROB_BITS)) >= w0;
        tmp[wpos & 255] = s0 as u16;
        wpos += usize::from(r0);
        s0 = if r0 { s0 >> 16 } else { s0 };

        let q3 = ((u64::from(s3) * recip[sym3]) >> 44) as u32;
        let q2 = ((u64::from(s2) * recip[sym2]) >> 44) as u32;
        let q1 = ((u64::from(s1) * recip[sym1]) >> 44) as u32;
        let q0 = ((u64::from(s0) * recip[sym0]) >> 44) as u32;
        s3 = s3 + q3 * (PROB_SCALE - w3) + c3;
        s2 = s2 + q2 * (PROB_SCALE - w2) + c2;
        s1 = s1 + q1 * (PROB_SCALE - w1) + c1;
        s0 = s0 + q0 * (PROB_SCALE - w0) + c0;
    }
    *state = [s0, s1, s2, s3];
    wpos
}

#[inline]
fn finish_mode_rans4_output(tables: &EncTables, state: [u32; 4], words_rev: &[u16]) -> Vec<u8> {
    let prefix_len = tables.hdr_len + 1 + 16;
    let mut out = vec![0u8; prefix_len + words_rev.len() * 2];
    out[..tables.hdr_len].copy_from_slice(&tables.hdr_buf[..tables.hdr_len]);
    out[tables.hdr_len] = 0; // mode = 0
    let st_off = tables.hdr_len + 1;
    out[st_off..st_off + 4].copy_from_slice(&state[0].to_le_bytes());
    out[st_off + 4..st_off + 8].copy_from_slice(&state[1].to_le_bytes());
    out[st_off + 8..st_off + 12].copy_from_slice(&state[2].to_le_bytes());
    out[st_off + 12..st_off + 16].copy_from_slice(&state[3].to_le_bytes());
    write_words_rev_into(&mut out[prefix_len..], words_rev);
    out
}

fn encode_mode_rans4(data: &[u8], tables: &EncTables) -> Vec<u8> {
    let fc = &tables.fc;
    let main_len = data.len() & !3;
    let mut state = [RANS_L; 4];

    // Fast no-Vec path for tiny streams (`<= 256` bytes): emit directly into a 512 B stack buffer.
    if data.len() <= 256 {
        let mut tmp = [0u16; 256];
        let mut wpos = 0usize;
        for i in (main_len..data.len()).rev() {
            let e = fc[data[i] as usize];
            let w = e >> 16;
            let c = e & 0xFFFF;
            let x = &mut state[i & 3];
            let cond = (*x >> (32 - PROB_BITS)) >= w;
            tmp[wpos & 255] = *x as u16;
            wpos += usize::from(cond);
            *x = if cond { *x >> 16 } else { *x };
            let q = rans_div(*x, w);
            *x = *x + q * (PROB_SCALE - w) + c;
        }
        let total_w = encode_4way_chunk_global(&data[..main_len], fc, &mut state, &mut tmp, wpos);
        return finish_mode_rans4_output(tables, state, &tmp[..total_w]);
    }

    let mut words_rev: Vec<u16> = Vec::with_capacity(data.len() / 2 + 16);
    for i in (main_len..data.len()).rev() {
        let e = fc[data[i] as usize];
        let w = e >> 16;
        let c = e & 0xFFFF;
        let x = &mut state[i & 3];
        if (*x >> (32 - PROB_BITS)) >= w {
            words_rev.push(*x as u16);
            *x >>= 16;
        }
        let q = rans_div(*x, w);
        *x = *x + q * (PROB_SCALE - w) + c;
    }

    let mut tmp = [0u16; 256];
    let mut blocks = data[..main_len].rchunks_exact(256);

    if data.len() >= 4096 {
        let local_recip = build_enc_recip(tables);
        for blk in blocks.by_ref() {
            let wpos = encode_4way_chunk_local(blk, fc, &local_recip, &mut state, &mut tmp);
            words_rev.extend_from_slice(&tmp[..wpos]);
        }
        let rem = blocks.remainder();
        if !rem.is_empty() {
            let wpos = encode_4way_chunk_local(rem, fc, &local_recip, &mut state, &mut tmp);
            words_rev.extend_from_slice(&tmp[..wpos]);
        }
    } else {
        for blk in blocks.by_ref() {
            let wpos = encode_4way_chunk_global(blk, fc, &mut state, &mut tmp, 0);
            words_rev.extend_from_slice(&tmp[..wpos]);
        }
        let rem = blocks.remainder();
        if !rem.is_empty() {
            let wpos = encode_4way_chunk_global(rem, fc, &mut state, &mut tmp, 0);
            words_rev.extend_from_slice(&tmp[..wpos]);
        }
    }

    finish_mode_rans4_output(tables, state, &words_rev)
}

/// Encode a byte slice using Recoil decoder-adaptive rANS with the given `RecoilConfig`.
pub fn encode_rans_recoil(data: &[u8], cfg: RecoilConfig) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    // Constant byte planes need neither a histogram nor an encoder table.
    // Reject nonconstant prefixes before comparing the full shifted slices.
    if data.len() >= 256 && data[1..65] == [data[0]; 64] && data[1..] == data[..data.len() - 1] {
        let sym = usize::from(data[0]);
        let mut single = vec![0; 34];
        single[sym >> 3] = 1 << (sym & 7);
        single[32..].copy_from_slice(&[0x80, 0x20]);
        return single;
    }
    let tables = match build_enc_tables(data) {
        Ok(t) => t,
        Err(single_sym_out) => return single_sym_out,
    };

    let target_splits = cfg.effective_splits(data.len()).min(MAX_SPLITS);
    if target_splits <= 1 || data.len() < 8 {
        return encode_mode_rans4(data, &tables);
    }

    // Single-lane rANS backwards pass recording renormalization-boundary split snapshots.
    // Right when `(x >> 20) >= w` fires at symbol `i`, pushing `lo = x as u16` at `idx_rev`
    // and shifting `x >>= 16`, the full 32-bit state right before decoding symbol `i + 1` is
    // `(u32::from(x_hi) << 16) | u32::from(lo)`, and the forward word cursor right before
    // symbol `i + 1` is `total_words - idx_rev`.
    let out_len = data.len();
    let fc = &tables.fc;
    let enc_recip = build_enc_recip(&tables);
    let mut x = RANS_L;
    let mut words_rev: Vec<u16> = Vec::with_capacity(out_len / 2 + 16);
    let mut splits_rev: [(usize, u16, usize); MAX_SPLITS] = [(0, 0, 0); MAX_SPLITS];
    let mut n_recorded = 0usize;
    let mut next_k = target_splits - 1;
    let mut last_sym = out_len;
    let mut next_target = ((out_len as u64 * next_k as u64) / target_splits as u64) as usize;

    let mut tmp = [0u16; 256];
    let mut pos = out_len;
    while pos > 0 {
        if pos > next_target {
            // Fast branchless segment: none of `data[next_target..pos]` can trigger a split.
            let seg = &data[next_target..pos];
            let mut blocks = seg.rchunks_exact(256);
            for blk in blocks.by_ref() {
                let mut wpos = 0usize;
                for &sym_u8 in blk.iter().rev() {
                    let sym = sym_u8 as usize;
                    let e = fc[sym];
                    let w = e >> 16;
                    let c = e & 0xFFFF;
                    let cond = (x >> (32 - PROB_BITS)) >= w;
                    tmp[wpos & 255] = x as u16;
                    wpos += usize::from(cond);
                    x = if cond { x >> 16 } else { x };
                    let q = ((u64::from(x) * enc_recip[sym]) >> 44) as u32;
                    x = x + q * (PROB_SCALE - w) + c;
                }
                words_rev.extend_from_slice(&tmp[..wpos]);
            }
            let rem = blocks.remainder();
            if !rem.is_empty() {
                let mut wpos = 0usize;
                for &sym_u8 in rem.iter().rev() {
                    let sym = sym_u8 as usize;
                    let e = fc[sym];
                    let w = e >> 16;
                    let c = e & 0xFFFF;
                    let cond = (x >> (32 - PROB_BITS)) >= w;
                    tmp[wpos & 255] = x as u16;
                    wpos += usize::from(cond);
                    x = if cond { x >> 16 } else { x };
                    let q = ((u64::from(x) * enc_recip[sym]) >> 44) as u32;
                    x = x + q * (PROB_SCALE - w) + c;
                }
                words_rev.extend_from_slice(&tmp[..wpos]);
            }
            pos = next_target;
            if pos == 0 {
                break;
            }
        }

        // At or below `next_target`: step symbol-by-symbol until the next renorm records a split.
        while pos > 0 {
            pos -= 1;
            let sym = data[pos] as usize;
            let e = fc[sym];
            let w = e >> 16;
            let c = e & 0xFFFF;
            let mut recorded = false;
            if (x >> (32 - PROB_BITS)) >= w {
                let idx_rev = words_rev.len();
                words_rev.push(x as u16);
                x >>= 16;
                let sym_pos = pos + 1;
                if next_k >= 1 && sym_pos <= next_target && sym_pos < last_sym {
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
                    next_target = if next_k >= 1 {
                        ((out_len as u64 * next_k as u64) / target_splits as u64) as usize
                    } else {
                        0
                    };
                    recorded = true;
                }
            }
            let q = ((u64::from(x) * enc_recip[sym]) >> 44) as u32;
            x = x + q * (PROB_SCALE - w) + c;
            if recorded {
                break;
            }
        }
    }

    if n_recorded == 0 {
        // Ultra-low-entropy stream with no internal renorm boundary: fall back to 4-way mode.
        return encode_mode_rans4(data, &tables);
    }

    let actual_splits = n_recorded + 1;
    let total_words = words_rev.len();
    let avg_word_step = (total_words / actual_splits) as u64;

    // Reserve header + mode + state_0 + split table (typical ~60 B) + exact stream bytes.
    let mut out = Vec::with_capacity(tables.hdr_len + 1 + 4 + actual_splits * 16 + total_words * 2);
    out.extend_from_slice(&tables.hdr_buf[..tables.hdr_len]);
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

    let prefix_len = out.len();
    out.resize(prefix_len + total_words * 2, 0);
    write_words_rev_into(&mut out[prefix_len..], &words_rev);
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
    /// Packed `(freq << 16) | cum` per active symbol (`freq in 1..=4095`, `cum in 0..=4095`).
    info: [u32; 256],
    /// Active symbol indices in ascending order (`0..n_syms`).
    used: [u8; 256],
    n_syms: usize,
    max_freq: u32,
    single_sym: Option<u8>,
    pos: usize,
}

fn parse_freq_header(input: &[u8]) -> Result<ParsedHeader, &'static str> {
    if input.len() < 32 {
        return Err("rans hdr");
    }

    let mut info = [0u32; 256];
    let mut used = [0u8; 256];
    let mut n_syms = 0usize;
    let mut pos = 32usize;
    let mut sum = 0u32;
    let mut max_freq = 0u32;
    let mut single_sym = None;

    for word_idx in 0..4usize {
        let mut bits =
            u64::from_le_bytes(input[word_idx * 8..word_idx * 8 + 8].try_into().unwrap());
        let base = word_idx << 6;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;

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
            let sym = base | bit;
            if f == PROB_SCALE {
                single_sym = Some(sym as u8);
            } else {
                info[sym] = (f << 16) | sum;
                used[n_syms] = sym as u8;
                n_syms += 1;
            }
            sum += f;
            if f > max_freq {
                max_freq = f;
            }
        }
    }

    if sum != PROB_SCALE {
        return Err("rans scale");
    }

    Ok(ParsedHeader {
        info,
        used,
        n_syms,
        max_freq,
        single_sym,
        pos,
    })
}

/// Build the 4 KiB symbol LUT for small streams (paired with `hdr.info: &[u32; 256]`).
fn build_compact_sym_lut(info: &[u32; 256], used: &[u8]) -> [u8; PROB_SCALE as usize] {
    let mut sym = [0u8; PROB_SCALE as usize];
    for &s in used {
        let e = info[s as usize];
        let f = (e >> 16) as usize;
        let start = (e & 0xFFFF) as usize;
        sym[start..start + f].fill(s);
    }
    sym
}

/// Full 16 KiB single-lookup decode LUT for medium/large streams.
///
/// Entry layout at slot `r in 0..4096`: `(freq << 20) | ((r - cum) << 8) | sym`.
/// Since `single_sym` (`freq == 4096`) is handled before LUT creation, `freq in 1..=4095` fits
/// directly in 12 bits with no `+ 1` adjustment, and pre-storing `slot = r - cum` eliminates both
/// the per-symbol subtraction and live `r` register pressure in the inner loop.
fn build_decode_lut(info: &[u32; 256], used: &[u8]) -> [u32; PROB_SCALE as usize] {
    let mut lut = [0u32; PROB_SCALE as usize];
    for &s in used {
        let e = info[s as usize];
        let f = e >> 16;
        let start = (e & 0xFFFF) as usize;
        let end = start + f as usize;
        let mut val = (f << 20) | u32::from(s);
        for dst in &mut lut[start..end] {
            *dst = val;
            val += 1 << 8;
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
        let sym_i = nominal_sym.checked_add(sym_resid).ok_or("rans split sym")?;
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

#[inline(always)]
fn read_u64_136_words(src: &[u8; 136], wpos: usize) -> u64 {
    let p = (wpos & 63) << 1;
    u64::from_le_bytes(src[p..p + 8].try_into().unwrap())
}

#[inline(always)]
fn refill_4way_u64(word: u64, s0: &mut u32, s1: &mut u32, s2: &mut u32, s3: &mut u32) -> usize {
    #[cfg(target_feature = "bmi2")]
    {
        let f0 = u32::from(*s0 < RANS_L);
        let f1 = u32::from(*s1 < RANS_L);
        let f2 = u32::from(*s2 < RANS_L);
        let f3 = u32::from(*s3 < RANS_L);
        let c1 = f0;
        let c2 = c1 + f1;
        let c3 = c2 + f2;
        let w0 = (word as u32) & 0xFFFF;
        let w1 = ((word >> (c1 << 4)) as u32) & 0xFFFF;
        let w2 = ((word >> (c2 << 4)) as u32) & 0xFFFF;
        let w3 = ((word >> (c3 << 4)) as u32) & 0xFFFF;
        *s0 = (*s0 << (f0 << 4)) | (w0 & 0u32.wrapping_sub(f0));
        *s1 = (*s1 << (f1 << 4)) | (w1 & 0u32.wrapping_sub(f1));
        *s2 = (*s2 << (f2 << 4)) | (w2 & 0u32.wrapping_sub(f2));
        *s3 = (*s3 << (f3 << 4)) | (w3 & 0u32.wrapping_sub(f3));
        (c3 + f3) as usize
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let f0 = *s0 < RANS_L;
        let f1 = *s1 < RANS_L;
        let f2 = *s2 < RANS_L;
        let f3 = *s3 < RANS_L;
        let c1 = u32::from(f0);
        let c2 = c1 + u32::from(f1);
        let c3 = c2 + u32::from(f2);
        let w0 = (word as u32) & 0xFFFF;
        let w1 = ((word >> (c1 << 4)) as u32) & 0xFFFF;
        let w2 = ((word >> (c2 << 4)) as u32) & 0xFFFF;
        let w3 = ((word >> (c3 << 4)) as u32) & 0xFFFF;
        *s0 = if f0 { (*s0 << 16) | w0 } else { *s0 };
        *s1 = if f1 { (*s1 << 16) | w1 } else { *s1 };
        *s2 = if f2 { (*s2 << 16) | w2 } else { *s2 };
        *s3 = if f3 { (*s3 << 16) | w3 } else { *s3 };
        (c3 + u32::from(f3)) as usize
    }
}

#[inline(always)]
fn step_u64_refill(lut: &[u32; PROB_SCALE as usize], s: &mut u32, w: &mut u64) -> (u8, usize) {
    let e = lut[(*s & PROB_MASK) as usize];
    let st = (e >> 20) * (*s >> PROB_BITS) + ((e >> 8) & PROB_MASK);
    #[cfg(target_feature = "bmi2")]
    {
        // Pure shift+mask arithmetic uses single-uop BMI2 `shlx`/`shrx` and prevents PGO
        // `SelectOptimize` from turning unpredictable rANS renormalization into branches.
        let f = u32::from(st < RANS_L);
        let shift = f << 4;
        *s = (st << shift) | (((*w as u32) & 0xFFFF) & 0u32.wrapping_sub(f));
        *w >>= shift;
        (e as u8, f as usize)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let f = st < RANS_L;
        *s = if f {
            (st << 16) | ((*w as u32) & 0xFFFF)
        } else {
            st
        };
        let next_w = *w >> 16;
        *w = if f { next_w } else { *w };
        (e as u8, usize::from(f))
    }
}

#[inline(always)]
fn step_u64_refill_last(lut: &[u32; PROB_SCALE as usize], s: &mut u32, w: u64) -> (u8, usize) {
    let e = lut[(*s & PROB_MASK) as usize];
    let st = (e >> 20) * (*s >> PROB_BITS) + ((e >> 8) & PROB_MASK);
    #[cfg(target_feature = "bmi2")]
    {
        let f = u32::from(st < RANS_L);
        let shift = f << 4;
        *s = (st << shift) | (((w as u32) & 0xFFFF) & 0u32.wrapping_sub(f));
        (e as u8, f as usize)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let f = st < RANS_L;
        *s = if f {
            (st << 16) | ((w as u32) & 0xFFFF)
        } else {
            st
        };
        (e as u8, usize::from(f))
    }
}

#[inline(always)]
fn decode_1way_4step(
    lut: &[u32; PROB_SCALE as usize],
    s: &mut u32,
    mut w: u64,
) -> ([u8; 4], usize) {
    let (y0, f0) = step_u64_refill(lut, s, &mut w);
    let (y1, f1) = step_u64_refill(lut, s, &mut w);
    let (y2, f2) = step_u64_refill(lut, s, &mut w);
    let (y3, f3) = step_u64_refill_last(lut, s, w);
    ([y0, y1, y2, y3], f0 + f1 + f2 + f3)
}

struct Batch2Out {
    out: [[u8; 4]; 2],
    words: [usize; 2],
}

#[inline(always)]
fn decode_2way_4step(
    lut: &[u32; PROB_SCALE as usize],
    s0: &mut u32,
    s1: &mut u32,
    mut w0: u64,
    mut w1: u64,
) -> Batch2Out {
    let (y00, f00) = step_u64_refill(lut, s0, &mut w0);
    let (y10, f10) = step_u64_refill(lut, s1, &mut w1);
    let mut c0 = f00;
    let mut c1 = f10;
    let mut p0 = u32::from(y00);
    let mut p1 = u32::from(y10);

    let (y01, f01) = step_u64_refill(lut, s0, &mut w0);
    let (y11, f11) = step_u64_refill(lut, s1, &mut w1);
    c0 += f01;
    c1 += f11;
    p0 |= u32::from(y01) << 8;
    p1 |= u32::from(y11) << 8;

    let (y02, f02) = step_u64_refill(lut, s0, &mut w0);
    let (y12, f12) = step_u64_refill(lut, s1, &mut w1);
    c0 += f02;
    c1 += f12;
    p0 |= u32::from(y02) << 16;
    p1 |= u32::from(y12) << 16;

    let (y03, f03) = step_u64_refill_last(lut, s0, w0);
    let (y13, f13) = step_u64_refill_last(lut, s1, w1);
    c0 += f03;
    c1 += f13;
    p0 |= u32::from(y03) << 24;
    p1 |= u32::from(y13) << 24;

    Batch2Out {
        out: [p0.to_le_bytes(), p1.to_le_bytes()],
        words: [c0, c1],
    }
}

struct Batch4Out {
    out: [[u8; 4]; 4],
    words: [usize; 4],
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_4way_4step(
    lut: &[u32; PROB_SCALE as usize],
    s0: &mut u32,
    s1: &mut u32,
    s2: &mut u32,
    s3: &mut u32,
    mut w0: u64,
    mut w1: u64,
    mut w2: u64,
    mut w3: u64,
) -> Batch4Out {
    let (y00, f00) = step_u64_refill(lut, s0, &mut w0);
    let (y10, f10) = step_u64_refill(lut, s1, &mut w1);
    let (y20, f20) = step_u64_refill(lut, s2, &mut w2);
    let (y30, f30) = step_u64_refill(lut, s3, &mut w3);
    let mut c0 = f00;
    let mut c1 = f10;
    let mut c2 = f20;
    let mut c3 = f30;
    let mut p0 = u32::from(y00);
    let mut p1 = u32::from(y10);
    let mut p2 = u32::from(y20);
    let mut p3 = u32::from(y30);

    let (y01, f01) = step_u64_refill(lut, s0, &mut w0);
    let (y11, f11) = step_u64_refill(lut, s1, &mut w1);
    let (y21, f21) = step_u64_refill(lut, s2, &mut w2);
    let (y31, f31) = step_u64_refill(lut, s3, &mut w3);
    c0 += f01;
    c1 += f11;
    c2 += f21;
    c3 += f31;
    p0 |= u32::from(y01) << 8;
    p1 |= u32::from(y11) << 8;
    p2 |= u32::from(y21) << 8;
    p3 |= u32::from(y31) << 8;

    let (y02, f02) = step_u64_refill(lut, s0, &mut w0);
    let (y12, f12) = step_u64_refill(lut, s1, &mut w1);
    let (y22, f22) = step_u64_refill(lut, s2, &mut w2);
    let (y32, f32) = step_u64_refill(lut, s3, &mut w3);
    c0 += f02;
    c1 += f12;
    c2 += f22;
    c3 += f32;
    p0 |= u32::from(y02) << 16;
    p1 |= u32::from(y12) << 16;
    p2 |= u32::from(y22) << 16;
    p3 |= u32::from(y32) << 16;

    let (y03, f03) = step_u64_refill_last(lut, s0, w0);
    let (y13, f13) = step_u64_refill_last(lut, s1, w1);
    let (y23, f23) = step_u64_refill_last(lut, s2, w2);
    let (y33, f33) = step_u64_refill_last(lut, s3, w3);
    c0 += f03;
    c1 += f13;
    c2 += f23;
    c3 += f33;
    p0 |= u32::from(y03) << 24;
    p1 |= u32::from(y13) << 24;
    p2 |= u32::from(y23) << 24;
    p3 |= u32::from(y33) << 24;

    Batch4Out {
        out: [
            p0.to_le_bytes(),
            p1.to_le_bytes(),
            p2.to_le_bytes(),
            p3.to_le_bytes(),
        ],
        words: [c0, c1, c2, c3],
    }
}

#[inline(always)]
fn refill_4way_136(
    src: &[u8; 136],
    wpos: &mut usize,
    s0: &mut u32,
    s1: &mut u32,
    s2: &mut u32,
    s3: &mut u32,
) {
    let word = read_u64_136_words(src, *wpos);
    *wpos += refill_4way_u64(word, s0, s1, s2, s3);
}

/// Decode Mode 0 (4-way interleaved single-chunk rANS) using the compact 4 KiB + 1 KiB LUT.
#[allow(clippy::too_many_arguments)]
fn decode_mode_rans4_compact(
    input: &[u8],
    pos: usize,
    out_len: usize,
    max_freq: u32,
    sym_lut: &[u8; PROB_SCALE as usize],
    info_lut: &[u32; 256],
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
    check_entropy_len_bound(out_len, stream.len() >> 1, 4, max_freq)?;

    let mut out = vec![0u8; out_len];
    let mut bpos = 0usize;
    let mut opos = 0usize;

    // Zero-bounds-check 64-byte (16 x 4-way) blocks while >= 136 input bytes remain.
    while opos + 64 <= out_len && bpos + 136 <= stream.len() {
        let src: &[u8; 136] = stream[bpos..bpos + 136].try_into().unwrap();
        let dst: &mut [u8; 64] = (&mut out[opos..opos + 64]).try_into().unwrap();
        let mut wpos = 0usize;
        for chunk in dst.chunks_exact_mut(4) {
            let r0 = s0 & PROB_MASK;
            let r1 = s1 & PROB_MASK;
            let r2 = s2 & PROB_MASK;
            let r3 = s3 & PROB_MASK;
            let y0 = sym_lut[r0 as usize];
            let y1 = sym_lut[r1 as usize];
            let y2 = sym_lut[r2 as usize];
            let y3 = sym_lut[r3 as usize];
            chunk[0] = y0;
            chunk[1] = y1;
            chunk[2] = y2;
            chunk[3] = y3;
            let e0 = info_lut[y0 as usize];
            let e1 = info_lut[y1 as usize];
            let e2 = info_lut[y2 as usize];
            let e3 = info_lut[y3 as usize];
            s0 = (e0 >> 16) * (s0 >> PROB_BITS) + (r0 - (e0 & 0xFFFF));
            s1 = (e1 >> 16) * (s1 >> PROB_BITS) + (r1 - (e1 & 0xFFFF));
            s2 = (e2 >> 16) * (s2 >> PROB_BITS) + (r2 - (e2 & 0xFFFF));
            s3 = (e3 >> 16) * (s3 >> PROB_BITS) + (r3 - (e3 & 0xFFFF));

            refill_4way_136(src, &mut wpos, &mut s0, &mut s1, &mut s2, &mut s3);
        }
        bpos += wpos << 1;
        opos += 64;
    }

    // Remaining chunks + 0..3 tail bytes.
    let slice = &mut out[opos..];
    let mut chunks = slice.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        let r0 = s0 & PROB_MASK;
        let r1 = s1 & PROB_MASK;
        let r2 = s2 & PROB_MASK;
        let r3 = s3 & PROB_MASK;
        let y0 = sym_lut[r0 as usize];
        let y1 = sym_lut[r1 as usize];
        let y2 = sym_lut[r2 as usize];
        let y3 = sym_lut[r3 as usize];
        chunk[0] = y0;
        chunk[1] = y1;
        chunk[2] = y2;
        chunk[3] = y3;
        let e0 = info_lut[y0 as usize];
        let e1 = info_lut[y1 as usize];
        let e2 = info_lut[y2 as usize];
        let e3 = info_lut[y3 as usize];
        s0 = (e0 >> 16) * (s0 >> PROB_BITS) + (r0 - (e0 & 0xFFFF));
        s1 = (e1 >> 16) * (s1 >> PROB_BITS) + (r1 - (e1 & 0xFFFF));
        s2 = (e2 >> 16) * (s2 >> PROB_BITS) + (r2 - (e2 & 0xFFFF));
        s3 = (e3 >> 16) * (s3 >> PROB_BITS) + (r3 - (e3 & 0xFFFF));

        if bpos + 8 <= stream.len() {
            let word = u64::from_le_bytes(stream[bpos..bpos + 8].try_into().unwrap());
            bpos += refill_4way_u64(word, &mut s0, &mut s1, &mut s2, &mut s3) << 1;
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
            let y = sym_lut[r as usize];
            *dst = y;
            let e = info_lut[y as usize];
            *st = (e >> 16) * (*st >> PROB_BITS) + (r - (e & 0xFFFF));
            refill_scalar(stream, &mut bpos, st)?;
        }
        [s0, s1, s2, s3] = states;
    }

    if bpos != stream.len() {
        return Err("rans trailing");
    }
    if s0 != RANS_L || s1 != RANS_L || s2 != RANS_L || s3 != RANS_L {
        return Err("rans final state");
    }
    Ok(out)
}

/// Decode Mode 0 (4-way interleaved single-chunk rANS) using the 16 KiB single-lookup LUT.
fn decode_mode_rans4(
    input: &[u8],
    pos: usize,
    out_len: usize,
    max_freq: u32,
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
    check_entropy_len_bound(out_len, stream.len() >> 1, 4, max_freq)?;

    let mut out = vec![0u8; out_len];
    let mut bpos = 0usize;
    let mut opos = 0usize;

    while opos + 64 <= out_len && bpos + 136 <= stream.len() {
        let src: &[u8; 136] = stream[bpos..bpos + 136].try_into().unwrap();
        let dst: &mut [u8; 64] = (&mut out[opos..opos + 64]).try_into().unwrap();
        let mut wpos = 0usize;
        for chunk in dst.chunks_exact_mut(4) {
            let e0 = lut[(s0 & PROB_MASK) as usize];
            let e1 = lut[(s1 & PROB_MASK) as usize];
            let e2 = lut[(s2 & PROB_MASK) as usize];
            let e3 = lut[(s3 & PROB_MASK) as usize];
            chunk[0] = e0 as u8;
            chunk[1] = e1 as u8;
            chunk[2] = e2 as u8;
            chunk[3] = e3 as u8;
            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & PROB_MASK);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & PROB_MASK);
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & PROB_MASK);
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & PROB_MASK);

            refill_4way_136(src, &mut wpos, &mut s0, &mut s1, &mut s2, &mut s3);
        }
        bpos += wpos << 1;
        opos += 64;
    }

    let mut chunks = out[opos..].chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];
        chunk[0] = e0 as u8;
        chunk[1] = e1 as u8;
        chunk[2] = e2 as u8;
        chunk[3] = e3 as u8;
        s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & PROB_MASK);
        s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & PROB_MASK);
        s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & PROB_MASK);
        s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & PROB_MASK);

        if bpos + 8 <= stream.len() {
            let word = u64::from_le_bytes(stream[bpos..bpos + 8].try_into().unwrap());
            bpos += refill_4way_u64(word, &mut s0, &mut s1, &mut s2, &mut s3) << 1;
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
            let e = lut[(*st & PROB_MASK) as usize];
            *dst = e as u8;
            *st = (e >> 20) * (*st >> PROB_BITS) + ((e >> 8) & PROB_MASK);
            refill_scalar(stream, &mut bpos, st)?;
        }
        [s0, s1, s2, s3] = states;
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

        // Tier 1: zero-bounds-check 64-symbol blocks (16 x 4-step u64 batches).
        while rem >= 64 && end_bpos - bpos >= 136 {
            let src: &[u8; 136] = stream[bpos..bpos + 136].try_into().unwrap();
            let dst: &mut [u8; 64] = (&mut out[opos..opos + 64]).try_into().unwrap();
            let mut wpos = 0usize;
            for k in 0..16usize {
                let (bytes, words) = decode_1way_4step(lut, &mut s, read_u64_136_words(src, wpos));
                let off = k << 2;
                dst[off..off + 4].copy_from_slice(&bytes);
                wpos += words;
            }
            bpos += wpos << 1;
            opos += 64;
            rem -= 64;
        }

        // Tier 2: 4-step u64 batches while >= 4 syms and >= 8 bytes remain.
        while rem >= 4 && end_bpos - bpos >= 8 {
            let w = u64::from_le_bytes(stream[bpos..bpos + 8].try_into().unwrap());
            let (bytes, words) = decode_1way_4step(lut, &mut s, w);
            out[opos..opos + 4].copy_from_slice(&bytes);
            bpos += words << 1;
            opos += 4;
            rem -= 4;
        }

        // Tier 3: 1-symbol branchless loop while >= 2 bytes remain.
        while rem > 0 && end_bpos - bpos >= 2 {
            let e = lut[(s & PROB_MASK) as usize];
            out[opos] = e as u8;
            s = (e >> 20) * (s >> PROB_BITS) + ((e >> 8) & PROB_MASK);
            let f = s < RANS_L;
            let w = u32::from(u16::from_le_bytes([stream[bpos], stream[bpos + 1]]));
            s = if f { (s << 16) | w } else { s };
            bpos += usize::from(f) << 1;
            opos += 1;
            rem -= 1;
        }

        // Tier 4: bounded tail when < 2 bytes remain in split.
        if rem > 0 {
            for dst in &mut out[opos..opos + rem] {
                let e = lut[(s & PROB_MASK) as usize];
                *dst = e as u8;
                s = (e >> 20) * (s >> PROB_BITS) + ((e >> 8) & PROB_MASK);
                refill_bounded(stream, end_bpos, &mut bpos, &mut s)?;
            }
            opos += rem;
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
        let mut rem = l0.rem_syms.min(l1.rem_syms);
        let start_rem = rem;
        let (mut s0, mut b0, mut o0) = (l0.state, l0.bpos, l0.out_pos);
        let (mut s1, mut b1, mut o1) = (l1.state, l1.bpos, l1.out_pos);
        let (end_b0, end_b1) = (l0.end_bpos, l1.end_bpos);

        // Tier 1: zero-bounds-check 64-symbol blocks (16 x 4-step u64 batches) with stack staging.
        let mut obuf = [[0u8; 64]; 2];
        while rem >= 64 && end_b0 - b0 >= 136 && end_b1 - b1 >= 136 {
            let src0: &[u8; 136] = stream[b0..b0 + 136].try_into().unwrap();
            let src1: &[u8; 136] = stream[b1..b1 + 136].try_into().unwrap();
            let (mut w0, mut w1) = (0usize, 0usize);
            for k in 0..16usize {
                let batch = decode_2way_4step(
                    lut,
                    &mut s0,
                    &mut s1,
                    read_u64_136_words(src0, w0),
                    read_u64_136_words(src1, w1),
                );
                let off = k << 2;
                obuf[0][off..off + 4].copy_from_slice(&batch.out[0]);
                obuf[1][off..off + 4].copy_from_slice(&batch.out[1]);
                w0 += batch.words[0];
                w1 += batch.words[1];
            }
            out0[o0..o0 + 64].copy_from_slice(&obuf[0]);
            out1[o1..o1 + 64].copy_from_slice(&obuf[1]);
            b0 += w0 << 1;
            b1 += w1 << 1;
            o0 += 64;
            o1 += 64;
            rem -= 64;
        }

        // Tier 2: 4-step u64 batches while >= 4 syms and >= 8 bytes remain.
        while rem >= 4 && end_b0 - b0 >= 8 && end_b1 - b1 >= 8 {
            let batch = decode_2way_4step(
                lut,
                &mut s0,
                &mut s1,
                u64::from_le_bytes(stream[b0..b0 + 8].try_into().unwrap()),
                u64::from_le_bytes(stream[b1..b1 + 8].try_into().unwrap()),
            );
            out0[o0..o0 + 4].copy_from_slice(&batch.out[0]);
            out1[o1..o1 + 4].copy_from_slice(&batch.out[1]);
            b0 += batch.words[0] << 1;
            b1 += batch.words[1] << 1;
            o0 += 4;
            o1 += 4;
            rem -= 4;
        }

        // Tier 3: 1-symbol 2-way loop while >= 1 sym and >= 2 bytes remain per lane.
        while rem > 0 && end_b0 - b0 >= 2 && end_b1 - b1 >= 2 {
            let e0 = lut[(s0 & PROB_MASK) as usize];
            let e1 = lut[(s1 & PROB_MASK) as usize];
            out0[o0] = e0 as u8;
            out1[o1] = e1 as u8;
            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & PROB_MASK);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & PROB_MASK);

            let f0 = s0 < RANS_L;
            let f1 = s1 < RANS_L;
            let w0 = u32::from(u16::from_le_bytes([stream[b0], stream[b0 + 1]]));
            let w1 = u32::from(u16::from_le_bytes([stream[b1], stream[b1 + 1]]));
            s0 = if f0 { (s0 << 16) | w0 } else { s0 };
            s1 = if f1 { (s1 << 16) | w1 } else { s1 };
            b0 += usize::from(f0) << 1;
            b1 += usize::from(f1) << 1;
            o0 += 1;
            o1 += 1;
            rem -= 1;
        }

        let done = start_rem - rem;
        l0.state = s0;
        l0.bpos = b0;
        l0.rem_syms -= done;
        l0.out_pos = o0;
        l1.state = s1;
        l1.bpos = b1;
        l1.rem_syms -= done;
        l1.out_pos = o1;

        if l0.rem_syms > 0 && l0.end_bpos - l0.bpos < 2 {
            l0.drain_current_split(stream, lut, out0)?;
        }
        if l1.rem_syms > 0 && l1.end_bpos - l1.bpos < 2 {
            l1.drain_current_split(stream, lut, out1)?;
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

#[inline(never)]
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
        let mut rem = l0
            .rem_syms
            .min(l1.rem_syms)
            .min(l2.rem_syms)
            .min(l3.rem_syms);
        let start_rem = rem;
        let (mut s0, mut b0, mut o0) = (l0.state, l0.bpos, l0.out_pos);
        let (mut s1, mut b1, mut o1) = (l1.state, l1.bpos, l1.out_pos);
        let (mut s2, mut b2, mut o2) = (l2.state, l2.bpos, l2.out_pos);
        let (mut s3, mut b3, mut o3) = (l3.state, l3.bpos, l3.out_pos);
        let (end_b0, end_b1, end_b2, end_b3) = (l0.end_bpos, l1.end_bpos, l2.end_bpos, l3.end_bpos);

        // Tier 1: zero-bounds-check 64-symbol blocks (16 x 4-step u64 batches = 256 syms/block)
        // staged through a 256-byte stack buffer to avoid 4K aliasing and GPR spills.
        let mut obuf = [[0u8; 64]; 4];
        while rem >= 64
            && end_b0 - b0 >= 136
            && end_b1 - b1 >= 136
            && end_b2 - b2 >= 136
            && end_b3 - b3 >= 136
        {
            let src0: &[u8; 136] = stream[b0..b0 + 136].try_into().unwrap();
            let src1: &[u8; 136] = stream[b1..b1 + 136].try_into().unwrap();
            let src2: &[u8; 136] = stream[b2..b2 + 136].try_into().unwrap();
            let src3: &[u8; 136] = stream[b3..b3 + 136].try_into().unwrap();

            let (mut w0, mut w1, mut w2, mut w3) = (0usize, 0usize, 0usize, 0usize);
            for k in 0..16usize {
                let batch = decode_4way_4step(
                    lut,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                    &mut s3,
                    read_u64_136_words(src0, w0),
                    read_u64_136_words(src1, w1),
                    read_u64_136_words(src2, w2),
                    read_u64_136_words(src3, w3),
                );
                let off = k << 2;
                obuf[0][off..off + 4].copy_from_slice(&batch.out[0]);
                obuf[1][off..off + 4].copy_from_slice(&batch.out[1]);
                obuf[2][off..off + 4].copy_from_slice(&batch.out[2]);
                obuf[3][off..off + 4].copy_from_slice(&batch.out[3]);
                w0 += batch.words[0];
                w1 += batch.words[1];
                w2 += batch.words[2];
                w3 += batch.words[3];
            }

            out0[o0..o0 + 64].copy_from_slice(&obuf[0]);
            out1[o1..o1 + 64].copy_from_slice(&obuf[1]);
            out2[o2..o2 + 64].copy_from_slice(&obuf[2]);
            out3[o3..o3 + 64].copy_from_slice(&obuf[3]);
            b0 += w0 << 1;
            b1 += w1 << 1;
            b2 += w2 << 1;
            b3 += w3 << 1;
            o0 += 64;
            o1 += 64;
            o2 += 64;
            o3 += 64;
            rem -= 64;
        }

        // Tier 2: 4-step u64 batches while >= 4 syms and >= 8 bytes remain per lane.
        while rem >= 4
            && end_b0 - b0 >= 8
            && end_b1 - b1 >= 8
            && end_b2 - b2 >= 8
            && end_b3 - b3 >= 8
        {
            let batch = decode_4way_4step(
                lut,
                &mut s0,
                &mut s1,
                &mut s2,
                &mut s3,
                u64::from_le_bytes(stream[b0..b0 + 8].try_into().unwrap()),
                u64::from_le_bytes(stream[b1..b1 + 8].try_into().unwrap()),
                u64::from_le_bytes(stream[b2..b2 + 8].try_into().unwrap()),
                u64::from_le_bytes(stream[b3..b3 + 8].try_into().unwrap()),
            );
            out0[o0..o0 + 4].copy_from_slice(&batch.out[0]);
            out1[o1..o1 + 4].copy_from_slice(&batch.out[1]);
            out2[o2..o2 + 4].copy_from_slice(&batch.out[2]);
            out3[o3..o3 + 4].copy_from_slice(&batch.out[3]);
            b0 += batch.words[0] << 1;
            b1 += batch.words[1] << 1;
            b2 += batch.words[2] << 1;
            b3 += batch.words[3] << 1;
            o0 += 4;
            o1 += 4;
            o2 += 4;
            o3 += 4;
            rem -= 4;
        }

        // Tier 3: 1-symbol 4-way loop while >= 1 sym and >= 2 bytes remain per lane.
        while rem > 0
            && end_b0 - b0 >= 2
            && end_b1 - b1 >= 2
            && end_b2 - b2 >= 2
            && end_b3 - b3 >= 2
        {
            let e0 = lut[(s0 & PROB_MASK) as usize];
            let e1 = lut[(s1 & PROB_MASK) as usize];
            let e2 = lut[(s2 & PROB_MASK) as usize];
            let e3 = lut[(s3 & PROB_MASK) as usize];
            out0[o0] = e0 as u8;
            out1[o1] = e1 as u8;
            out2[o2] = e2 as u8;
            out3[o3] = e3 as u8;
            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & PROB_MASK);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & PROB_MASK);
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & PROB_MASK);
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & PROB_MASK);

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
            o0 += 1;
            o1 += 1;
            o2 += 1;
            o3 += 1;
            rem -= 1;
        }

        let done = start_rem - rem;
        l0.state = s0;
        l0.bpos = b0;
        l0.rem_syms -= done;
        l0.out_pos = o0;
        l1.state = s1;
        l1.bpos = b1;
        l1.rem_syms -= done;
        l1.out_pos = o1;
        l2.state = s2;
        l2.bpos = b2;
        l2.rem_syms -= done;
        l2.out_pos = o2;
        l3.state = s3;
        l3.bpos = b3;
        l3.rem_syms -= done;
        l3.out_pos = o3;

        if l0.rem_syms > 0 && l0.end_bpos - l0.bpos < 2 {
            l0.drain_current_split(stream, lut, out0)?;
        }
        if l1.rem_syms > 0 && l1.end_bpos - l1.bpos < 2 {
            l1.drain_current_split(stream, lut, out1)?;
        }
        if l2.rem_syms > 0 && l2.end_bpos - l2.bpos < 2 {
            l2.drain_current_split(stream, lut, out2)?;
        }
        if l3.rem_syms > 0 && l3.end_bpos - l3.bpos < 2 {
            l3.drain_current_split(stream, lut, out3)?;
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
/// Minimum output symbols per active AVX2 lane (`8`-way or `16`-way) required to dispatch to
/// AVX2 instead of the 4-way `u64`-batched scalar kernel.
///
/// Below this threshold (e.g. `32 KiB` lanes at 16 splits = `2 KiB`/lane), the 4-way
/// `u64`-batched scalar kernel merges splits into 4 longer runs with a 256 B staging buffer and
/// zero AVX2 LUT-gather/setup/tail overhead. At `>= 8 KiB`/lane (`>= 64 KiB` for 8-way,
/// `>= 128 KiB` for 16-way — e.g. `160 KiB` lanes at 16 splits = `10 KiB`/lane), the 4-step
/// `u64`-batched AVX2 kernel amortizes setup and beats scalar.
const AVX2_MIN_GROUP_SYMS: usize = 8 * 1024;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline(always)]
fn avx2_target_groups(out_len: usize, num_splits: usize) -> usize {
    if !has_avx2() {
        return 4usize.min(num_splits);
    }
    if num_splits >= 16 && out_len >= 16 * AVX2_MIN_GROUP_SYMS {
        16
    } else if num_splits >= 8 && out_len >= 8 * AVX2_MIN_GROUP_SYMS {
        8
    } else {
        4usize.min(num_splits)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2 {
    use super::{LaneState, SplitPoint, MAX_SPLITS, PROB_MASK, PROB_SCALE};
    use core::arch::x86_64::*;

    /// Load 4 consecutive 64-bit stream refill words (each holding 4 `u16` words for 4 steps)
    /// for logical lanes `0..4` into `w_lo` and `4..8` into `w_hi`.
    ///
    /// # Safety
    /// - Caller must ensure AVX2 is supported.
    /// - For every `i in 0..8`, `bpos[i] + 8 <= stream_len`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_8way_u64(stream_ptr: *const u8, bpos: &[usize; 8]) -> (__m256i, __m256i) {
        // SAFETY: caller guarantees `bpos[i] + 8 <= stream_len` for all `i in 0..8`.
        unsafe {
            let w_lo = _mm256_setr_epi64x(
                core::ptr::read_unaligned(stream_ptr.add(bpos[0]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[1]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[2]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[3]) as *const i64),
            );
            let w_hi = _mm256_setr_epi64x(
                core::ptr::read_unaligned(stream_ptr.add(bpos[4]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[5]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[6]) as *const i64),
                core::ptr::read_unaligned(stream_ptr.add(bpos[7]) as *const i64),
            );
            (w_lo, w_hi)
        }
    }

    /// Advance 8 independent Recoil lanes (packed in lane order `[0, 4, 1, 5, 2, 6, 3, 7]`) by 1
    /// symbol using a single AVX2 LUT gather and in-register `u64`-batched branchless
    /// renormalization (zero `vpgatherdd` on the compressed byte stream).
    ///
    /// # Safety
    /// - Caller must ensure AVX2 is supported.
    /// - `lut_ptr` points to a valid `[u32; 4096]` table.
    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn step_8way_avx2_u64<const SHIFT_WORDS: bool, const BINARY: bool>(
        s: &mut __m256i,
        w_lo: &mut __m256i,
        w_hi: &mut __m256i,
        acc_lo: &mut u32,
        acc_hi: &mut u32,
        lut_ptr: *const i32,
        v_mask: __m256i,
        v_zero: __m256i,
        v_16_lo: __m256i,
    ) -> __m256i {
        let r = _mm256_and_si256(*s, v_mask);
        // A two-symbol CDF is a single threshold. Reconstruct the same
        // packed entry in registers without a data-dependent gather.
        let e = if BINARY {
            // SAFETY: first and last entries of the validated 4096-slot LUT.
            let (lo, hi) = unsafe { (*lut_ptr as u32, *lut_ptr.add(PROB_MASK as usize) as u32) };
            let split = lo >> 20;
            let first = _mm256_cmpgt_epi32(_mm256_set1_epi32(split as i32), r);
            // Last entry minus 4095 slot increments is the affine intercept
            // of the second symbol (wrapping modulo 2^32).
            let bias = _mm256_blendv_epi8(
                _mm256_set1_epi32(hi.wrapping_sub(PROB_MASK << 8) as i32),
                _mm256_set1_epi32(lo as i32),
                first,
            );
            _mm256_add_epi32(bias, _mm256_slli_epi32::<8>(r))
        } else {
            // SAFETY: all indices are masked to 0..4096.
            unsafe { _mm256_i32gather_epi32::<4>(lut_ptr, r) }
        };

        // Pure-integer extraction of the current low `u16` per lane in `[0, 4, 1, 5, 2, 6, 3, 7]`
        // order from `w_lo = [L0, L1 | L2, L3]` and `w_hi = [L4, L5 | L6, L7]`.
        let words = _mm256_blend_epi32::<0xAA>(*w_lo, _mm256_slli_epi64::<32>(*w_hi));

        let freq = _mm256_srli_epi32::<20>(e);
        let s_hi = _mm256_srli_epi32::<12>(*s);
        let slot = _mm256_and_si256(_mm256_srli_epi32::<8>(e), v_mask);
        let s_next = _mm256_add_epi32(_mm256_mullo_epi32(freq, s_hi), slot);

        // `s_next < RANS_L` (65536) iff `(s_next >> 16) == 0`, valid for all `u32`.
        let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(s_next), v_zero);
        // Combine `(s_next << 16)` in each high `u16` with `words` low `u16` in one `vpblendw`.
        let s_refill = _mm256_blend_epi16::<0x55>(_mm256_slli_epi32::<16>(s_next), words);
        *s = _mm256_blendv_epi8(s_next, s_refill, need);

        if SHIFT_WORDS {
            // Shift each 64-bit refill word right by 16 iff its corresponding 32-bit `need` lane
            // is -1 using single-uop `vpsrlvq` (avoiding `vpshufd` + `vpblendvb` port-5 pressure).
            let sh_lo = _mm256_and_si256(need, v_16_lo);
            let sh_hi = _mm256_and_si256(_mm256_srli_epi64::<32>(need), v_16_lo);
            *w_lo = _mm256_srlv_epi64(*w_lo, sh_lo);
            *w_hi = _mm256_srlv_epi64(*w_hi, sh_hi);
        }

        // Accumulate 2-byte refill deltas for 4 steps in two GPRs via carry-free 4-bit SWAR spread:
        // `(nibble * 0x0040_8102) & 0x0202_0202` maps bits `[b0, b1, b2, b3]` to `[2*b0, 2*b1, 2*b2, 2*b3]`.
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(need)) as u32;
        *acc_lo += (mask & 0xF).wrapping_mul(0x0040_8102) & 0x0202_0202;
        *acc_hi += (mask >> 4).wrapping_mul(0x0040_8102) & 0x0202_0202;
        e
    }

    #[inline(always)]
    fn advance_8way_bpos(bpos: &mut [usize; 8], acc_lo: u32, acc_hi: u32) {
        bpos[0] += (acc_lo & 0xFF) as usize;
        bpos[4] += ((acc_lo >> 8) & 0xFF) as usize;
        bpos[1] += ((acc_lo >> 16) & 0xFF) as usize;
        bpos[5] += (acc_lo >> 24) as usize;
        bpos[2] += (acc_hi & 0xFF) as usize;
        bpos[6] += ((acc_hi >> 8) & 0xFF) as usize;
        bpos[3] += ((acc_hi >> 16) & 0xFF) as usize;
        bpos[7] += (acc_hi >> 24) as usize;
    }

    /// Store one packed 4-byte-per-lane vector (`p` in `[0, 4, 1, 5, 2, 6, 3, 7]` order) into
    /// `buf[off..off+8][q]` (tail helper for `< 4` remaining quads).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_8_u32_into_buf<const N: usize>(
        p: __m256i,
        buf: &mut [[u32; 16]; N],
        off: usize,
        q: usize,
    ) {
        let lo = _mm256_castsi256_si128(p);
        let hi = _mm256_extracti128_si256::<1>(p);
        buf[off][q] = _mm_cvtsi128_si32(lo) as u32;
        buf[off + 4][q] = _mm_extract_epi32::<1>(lo) as u32;
        buf[off + 1][q] = _mm_extract_epi32::<2>(lo) as u32;
        buf[off + 5][q] = _mm_extract_epi32::<3>(lo) as u32;
        buf[off + 2][q] = _mm_cvtsi128_si32(hi) as u32;
        buf[off + 6][q] = _mm_extract_epi32::<1>(hi) as u32;
        buf[off + 3][q] = _mm_extract_epi32::<2>(hi) as u32;
        buf[off + 7][q] = _mm_extract_epi32::<3>(hi) as u32;
    }

    /// Transpose 4 consecutive quads `p0..p3` (each holding 8 packed 4-byte outputs in
    /// `[0, 4, 1, 5, 2, 6, 3, 7]` lane order) into 8 contiguous 16-byte lane runs in
    /// `buf[off..off + 8][q_base..q_base + 4]`.
    ///
    /// # Safety
    /// - Caller must ensure AVX2 is supported, `off + 8 <= N`, and `q_base + 4 <= 16`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_store_4x8_into_buf<const N: usize>(
        p0: __m256i,
        p1: __m256i,
        p2: __m256i,
        p3: __m256i,
        buf: &mut [[u32; 16]; N],
        off: usize,
        q_base: usize,
    ) {
        assert!(N >= 8 && off <= N - 8 && q_base <= 12);
        let t0 = _mm256_unpacklo_epi32(p0, p1);
        let t1 = _mm256_unpackhi_epi32(p0, p1);
        let t2 = _mm256_unpacklo_epi32(p2, p3);
        let t3 = _mm256_unpackhi_epi32(p2, p3);

        // `u0` = [L0:(q0..q3) | L2:(q0..q3)], `u1` = [L4:(q0..q3) | L6:(q0..q3)]
        // `u2` = [L1:(q0..q3) | L3:(q0..q3)], `u3` = [L5:(q0..q3) | L7:(q0..q3)]
        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);

        // SAFETY: `off + 8 <= N` and `q_base + 4 <= 16`, so each pointer has 16 writable bytes.
        unsafe {
            _mm_storeu_si128(
                buf[off].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_castsi256_si128(u0),
            );
            _mm_storeu_si128(
                buf[off + 2].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_extracti128_si256::<1>(u0),
            );
            _mm_storeu_si128(
                buf[off + 4].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_castsi256_si128(u1),
            );
            _mm_storeu_si128(
                buf[off + 6].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_extracti128_si256::<1>(u1),
            );
            _mm_storeu_si128(
                buf[off + 1].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_castsi256_si128(u2),
            );
            _mm_storeu_si128(
                buf[off + 3].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_extracti128_si256::<1>(u2),
            );
            _mm_storeu_si128(
                buf[off + 5].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_castsi256_si128(u3),
            );
            _mm_storeu_si128(
                buf[off + 7].as_mut_ptr().add(q_base) as *mut __m128i,
                _mm256_extracti128_si256::<1>(u3),
            );
        }
    }

    /// Run as many 4-symbol quads as possible (up to `max_steps`) across 8 Recoil lanes using
    /// `u64`-batched scalar stream loads, single-gather AVX2 LUT lookups, and a 64-byte/lane
    /// staging buffer (512 B total) to eliminate L1d 4K-aliasing conflicts.
    ///
    /// Returns the exact number of decoded symbols per lane (always a multiple of 4, `<= max_steps`).
    ///
    /// # Safety
    /// - Caller must ensure AVX2 is supported.
    /// - `stream_ptr` is valid for `stream_len` readable bytes; `lut_ptr` points to `[u32; 4096]`.
    /// - Every `out_ptrs[i]` is valid for `max_steps` non-aliasing byte writes.
    #[target_feature(enable = "avx2")]
    unsafe fn run_8way_chunk<const BINARY: bool>(
        stream_ptr: *const u8,
        stream_len: usize,
        lut_ptr: *const i32,
        states: &mut [u32; 8],
        bpos: &mut [usize; 8],
        out_ptrs: [*mut u8; 8],
        max_steps: usize,
    ) -> usize {
        let v_mask = _mm256_set1_epi32(PROB_MASK as i32);
        let v_zero = _mm256_setzero_si256();
        let v_ff = _mm256_set1_epi32(0xFF);
        let v_16_lo = _mm256_set1_epi64x(16);

        // Pack states in `[0, 4, 1, 5, 2, 6, 3, 7]` order to match `load_8way_u64` + `vpblendd`.
        let mut s = _mm256_setr_epi32(
            states[0] as i32,
            states[4] as i32,
            states[1] as i32,
            states[5] as i32,
            states[2] as i32,
            states[6] as i32,
            states[3] as i32,
            states[7] as i32,
        );
        let mut buf = [[0u32; 16]; 8];
        let mut qtmp = [v_zero; 4];
        let mut base = 0usize;

        loop {
            let mut min_avail = usize::MAX;
            for &bp in bpos.iter() {
                min_avail = min_avail.min(stream_len.saturating_sub(bp));
            }
            // Each quad consumes <= 8 bytes per lane and reads 8 bytes at `bpos[i]..bpos[i] + 8`.
            // Thus `M = chunk_steps / 4` quads satisfy `bpos_j[i] + 8 <= bpos_0[i] + 8*M <= stream_len`.
            let chunk_steps = (max_steps - base).min(min_avail >> 1) & !3;
            if chunk_steps == 0 {
                break;
            }
            let target = base + chunk_steps;
            while base < target {
                let blk_quads = ((target - base) >> 2).min(16);
                let full_4 = blk_quads & !3;
                let mut q = 0usize;
                while q < full_4 {
                    for slot in &mut qtmp {
                        // SAFETY: `8 * M <= min_avail` proves `bpos[i] + 8 <= stream_len`.
                        unsafe {
                            let (mut w_lo, mut w_hi) = load_8way_u64(stream_ptr, bpos);
                            let (mut acc_lo, mut acc_hi) = (0u32, 0u32);

                            let e0 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s,
                                &mut w_lo,
                                &mut w_hi,
                                &mut acc_lo,
                                &mut acc_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let mut p = _mm256_and_si256(e0, v_ff);

                            let e1 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s,
                                &mut w_lo,
                                &mut w_hi,
                                &mut acc_lo,
                                &mut acc_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            p = _mm256_or_si256(
                                p,
                                _mm256_slli_epi32::<8>(_mm256_and_si256(e1, v_ff)),
                            );

                            let e2 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s,
                                &mut w_lo,
                                &mut w_hi,
                                &mut acc_lo,
                                &mut acc_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            p = _mm256_or_si256(
                                p,
                                _mm256_slli_epi32::<16>(_mm256_and_si256(e2, v_ff)),
                            );

                            let e3 = step_8way_avx2_u64::<false, BINARY>(
                                &mut s,
                                &mut w_lo,
                                &mut w_hi,
                                &mut acc_lo,
                                &mut acc_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            p = _mm256_or_si256(p, _mm256_slli_epi32::<24>(e3));

                            advance_8way_bpos(bpos, acc_lo, acc_hi);
                            *slot = p;
                        }
                    }
                    // SAFETY: `q + 4 <= full_4 <= blk_quads <= 16`.
                    unsafe {
                        transpose_store_4x8_into_buf(
                            qtmp[0], qtmp[1], qtmp[2], qtmp[3], &mut buf, 0, q,
                        );
                    }
                    q += 4;
                }
                while q < blk_quads {
                    // SAFETY: `8 * M <= min_avail` proves `bpos[i] + 8 <= stream_len` for all lanes.
                    unsafe {
                        let (mut w_lo, mut w_hi) = load_8way_u64(stream_ptr, bpos);
                        let (mut acc_lo, mut acc_hi) = (0u32, 0u32);

                        let e0 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s,
                            &mut w_lo,
                            &mut w_hi,
                            &mut acc_lo,
                            &mut acc_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let mut p = _mm256_and_si256(e0, v_ff);

                        let e1 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s,
                            &mut w_lo,
                            &mut w_hi,
                            &mut acc_lo,
                            &mut acc_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        p = _mm256_or_si256(p, _mm256_slli_epi32::<8>(_mm256_and_si256(e1, v_ff)));

                        let e2 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s,
                            &mut w_lo,
                            &mut w_hi,
                            &mut acc_lo,
                            &mut acc_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        p = _mm256_or_si256(p, _mm256_slli_epi32::<16>(_mm256_and_si256(e2, v_ff)));

                        let e3 = step_8way_avx2_u64::<false, BINARY>(
                            &mut s,
                            &mut w_lo,
                            &mut w_hi,
                            &mut acc_lo,
                            &mut acc_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        p = _mm256_or_si256(p, _mm256_slli_epi32::<24>(e3));

                        advance_8way_bpos(bpos, acc_lo, acc_hi);
                        store_8_u32_into_buf(p, &mut buf, 0, q);
                    }
                    q += 1;
                }
                let nbytes = blk_quads << 2;
                for i in 0..8 {
                    // SAFETY: `base + nbytes <= target <= max_steps <= outs[i].len()`, disjoint.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            buf[i].as_ptr() as *const u8,
                            out_ptrs[i].add(base),
                            nbytes,
                        );
                    }
                }
                base += nbytes;
            }
        }

        let mut s_tmp = [0u32; 8];
        // SAFETY: `s_tmp` is a 32-byte array.
        unsafe {
            _mm256_storeu_si256(s_tmp.as_mut_ptr() as *mut __m256i, s);
        }
        states[0] = s_tmp[0];
        states[4] = s_tmp[1];
        states[1] = s_tmp[2];
        states[5] = s_tmp[3];
        states[2] = s_tmp[4];
        states[6] = s_tmp[5];
        states[3] = s_tmp[6];
        states[7] = s_tmp[7];
        base
    }

    /// Run as many 4-symbol quads as possible (up to `max_steps`) across 16 Recoil lanes (two
    /// interleaved 8-lane `u64`-batched AVX2 chains) using a 64-byte/lane staging buffer (1 KiB
    /// total) to eliminate L1d 4K-aliasing conflicts and YMM register spills.
    ///
    /// Returns the exact number of decoded symbols per lane (always a multiple of 4, `<= max_steps`).
    ///
    /// # Safety
    /// - Caller must ensure AVX2 is supported.
    /// - `stream_ptr` is valid for `stream_len` readable bytes; `lut_ptr` points to `[u32; 4096]`.
    /// - Every `out_ptrs[i]` is valid for `max_steps` non-aliasing byte writes.
    #[target_feature(enable = "avx2")]
    unsafe fn run_16way_chunk<const BINARY: bool>(
        stream_ptr: *const u8,
        stream_len: usize,
        lut_ptr: *const i32,
        states: &mut [u32; 16],
        bpos: &mut [usize; 16],
        out_ptrs: [*mut u8; 16],
        max_steps: usize,
    ) -> usize {
        let v_mask = _mm256_set1_epi32(PROB_MASK as i32);
        let v_zero = _mm256_setzero_si256();
        let v_ff = _mm256_set1_epi32(0xFF);
        let v_16_lo = _mm256_set1_epi64x(16);

        let mut s_a = _mm256_setr_epi32(
            states[0] as i32,
            states[4] as i32,
            states[1] as i32,
            states[5] as i32,
            states[2] as i32,
            states[6] as i32,
            states[3] as i32,
            states[7] as i32,
        );
        let mut s_b = _mm256_setr_epi32(
            states[8] as i32,
            states[12] as i32,
            states[9] as i32,
            states[13] as i32,
            states[10] as i32,
            states[14] as i32,
            states[11] as i32,
            states[15] as i32,
        );
        let mut buf = [[0u32; 16]; 16];
        let mut qa_tmp = [v_zero; 4];
        let mut qb_tmp = [v_zero; 4];
        let mut base = 0usize;

        let (bpos_a_slice, bpos_b_slice) = bpos.split_at_mut(8);
        let bpos_a: &mut [usize; 8] = bpos_a_slice.try_into().unwrap();
        let bpos_b: &mut [usize; 8] = bpos_b_slice.try_into().unwrap();

        loop {
            let mut min_avail = usize::MAX;
            for &bp in bpos_a.iter().chain(bpos_b.iter()) {
                min_avail = min_avail.min(stream_len.saturating_sub(bp));
            }
            // Each quad consumes <= 8 bytes per lane and reads 8 bytes at `bpos[i]..bpos[i] + 8`.
            // Thus `M = chunk_steps / 4` quads satisfy `bpos_j[i] + 8 <= bpos_0[i] + 8*M <= stream_len`.
            let chunk_steps = (max_steps - base).min(min_avail >> 1) & !3;
            if chunk_steps == 0 {
                break;
            }
            let target = base + chunk_steps;
            while base < target {
                let blk_quads = ((target - base) >> 2).min(16);
                let full_4 = blk_quads & !3;
                let mut q = 0usize;
                while q < full_4 {
                    for j in 0..4usize {
                        // SAFETY: `8 * M <= min_avail` proves `bpos[i] + 8 <= stream_len` for all 16 lanes.
                        unsafe {
                            let (mut wa_lo, mut wa_hi) = load_8way_u64(stream_ptr, bpos_a);
                            let (mut wb_lo, mut wb_hi) = load_8way_u64(stream_ptr, bpos_b);
                            let (mut acc_a_lo, mut acc_a_hi) = (0u32, 0u32);
                            let (mut acc_b_lo, mut acc_b_hi) = (0u32, 0u32);

                            let ea0 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_a,
                                &mut wa_lo,
                                &mut wa_hi,
                                &mut acc_a_lo,
                                &mut acc_a_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let eb0 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_b,
                                &mut wb_lo,
                                &mut wb_hi,
                                &mut acc_b_lo,
                                &mut acc_b_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let mut pa = _mm256_and_si256(ea0, v_ff);
                            let mut pb = _mm256_and_si256(eb0, v_ff);

                            let ea1 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_a,
                                &mut wa_lo,
                                &mut wa_hi,
                                &mut acc_a_lo,
                                &mut acc_a_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let eb1 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_b,
                                &mut wb_lo,
                                &mut wb_hi,
                                &mut acc_b_lo,
                                &mut acc_b_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            pa = _mm256_or_si256(
                                pa,
                                _mm256_slli_epi32::<8>(_mm256_and_si256(ea1, v_ff)),
                            );
                            pb = _mm256_or_si256(
                                pb,
                                _mm256_slli_epi32::<8>(_mm256_and_si256(eb1, v_ff)),
                            );

                            let ea2 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_a,
                                &mut wa_lo,
                                &mut wa_hi,
                                &mut acc_a_lo,
                                &mut acc_a_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let eb2 = step_8way_avx2_u64::<true, BINARY>(
                                &mut s_b,
                                &mut wb_lo,
                                &mut wb_hi,
                                &mut acc_b_lo,
                                &mut acc_b_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            pa = _mm256_or_si256(
                                pa,
                                _mm256_slli_epi32::<16>(_mm256_and_si256(ea2, v_ff)),
                            );
                            pb = _mm256_or_si256(
                                pb,
                                _mm256_slli_epi32::<16>(_mm256_and_si256(eb2, v_ff)),
                            );

                            let ea3 = step_8way_avx2_u64::<false, BINARY>(
                                &mut s_a,
                                &mut wa_lo,
                                &mut wa_hi,
                                &mut acc_a_lo,
                                &mut acc_a_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            let eb3 = step_8way_avx2_u64::<false, BINARY>(
                                &mut s_b,
                                &mut wb_lo,
                                &mut wb_hi,
                                &mut acc_b_lo,
                                &mut acc_b_hi,
                                lut_ptr,
                                v_mask,
                                v_zero,
                                v_16_lo,
                            );
                            pa = _mm256_or_si256(pa, _mm256_slli_epi32::<24>(ea3));
                            pb = _mm256_or_si256(pb, _mm256_slli_epi32::<24>(eb3));

                            advance_8way_bpos(bpos_a, acc_a_lo, acc_a_hi);
                            advance_8way_bpos(bpos_b, acc_b_lo, acc_b_hi);
                            qa_tmp[j] = pa;
                            qb_tmp[j] = pb;
                        }
                    }
                    // SAFETY: `q + 4 <= full_4 <= blk_quads <= 16`.
                    unsafe {
                        transpose_store_4x8_into_buf(
                            qa_tmp[0], qa_tmp[1], qa_tmp[2], qa_tmp[3], &mut buf, 0, q,
                        );
                        transpose_store_4x8_into_buf(
                            qb_tmp[0], qb_tmp[1], qb_tmp[2], qb_tmp[3], &mut buf, 8, q,
                        );
                    }
                    q += 4;
                }
                while q < blk_quads {
                    // SAFETY: `8 * M <= min_avail` proves `bpos[i] + 8 <= stream_len` for all 16 lanes.
                    unsafe {
                        let (mut wa_lo, mut wa_hi) = load_8way_u64(stream_ptr, bpos_a);
                        let (mut wb_lo, mut wb_hi) = load_8way_u64(stream_ptr, bpos_b);
                        let (mut acc_a_lo, mut acc_a_hi) = (0u32, 0u32);
                        let (mut acc_b_lo, mut acc_b_hi) = (0u32, 0u32);

                        let ea0 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_a,
                            &mut wa_lo,
                            &mut wa_hi,
                            &mut acc_a_lo,
                            &mut acc_a_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let eb0 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_b,
                            &mut wb_lo,
                            &mut wb_hi,
                            &mut acc_b_lo,
                            &mut acc_b_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let mut pa = _mm256_and_si256(ea0, v_ff);
                        let mut pb = _mm256_and_si256(eb0, v_ff);

                        let ea1 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_a,
                            &mut wa_lo,
                            &mut wa_hi,
                            &mut acc_a_lo,
                            &mut acc_a_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let eb1 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_b,
                            &mut wb_lo,
                            &mut wb_hi,
                            &mut acc_b_lo,
                            &mut acc_b_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        pa = _mm256_or_si256(
                            pa,
                            _mm256_slli_epi32::<8>(_mm256_and_si256(ea1, v_ff)),
                        );
                        pb = _mm256_or_si256(
                            pb,
                            _mm256_slli_epi32::<8>(_mm256_and_si256(eb1, v_ff)),
                        );

                        let ea2 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_a,
                            &mut wa_lo,
                            &mut wa_hi,
                            &mut acc_a_lo,
                            &mut acc_a_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let eb2 = step_8way_avx2_u64::<true, BINARY>(
                            &mut s_b,
                            &mut wb_lo,
                            &mut wb_hi,
                            &mut acc_b_lo,
                            &mut acc_b_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        pa = _mm256_or_si256(
                            pa,
                            _mm256_slli_epi32::<16>(_mm256_and_si256(ea2, v_ff)),
                        );
                        pb = _mm256_or_si256(
                            pb,
                            _mm256_slli_epi32::<16>(_mm256_and_si256(eb2, v_ff)),
                        );

                        let ea3 = step_8way_avx2_u64::<false, BINARY>(
                            &mut s_a,
                            &mut wa_lo,
                            &mut wa_hi,
                            &mut acc_a_lo,
                            &mut acc_a_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        let eb3 = step_8way_avx2_u64::<false, BINARY>(
                            &mut s_b,
                            &mut wb_lo,
                            &mut wb_hi,
                            &mut acc_b_lo,
                            &mut acc_b_hi,
                            lut_ptr,
                            v_mask,
                            v_zero,
                            v_16_lo,
                        );
                        pa = _mm256_or_si256(pa, _mm256_slli_epi32::<24>(ea3));
                        pb = _mm256_or_si256(pb, _mm256_slli_epi32::<24>(eb3));

                        advance_8way_bpos(bpos_a, acc_a_lo, acc_a_hi);
                        advance_8way_bpos(bpos_b, acc_b_lo, acc_b_hi);
                        store_8_u32_into_buf(pa, &mut buf, 0, q);
                        store_8_u32_into_buf(pb, &mut buf, 8, q);
                    }
                    q += 1;
                }
                let nbytes = blk_quads << 2;
                for i in 0..16 {
                    // SAFETY: `base + nbytes <= target <= max_steps <= outs[i].len()`, disjoint.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            buf[i].as_ptr() as *const u8,
                            out_ptrs[i].add(base),
                            nbytes,
                        );
                    }
                }
                base += nbytes;
            }
        }

        let mut sa_tmp = [0u32; 8];
        let mut sb_tmp = [0u32; 8];
        // SAFETY: `sa_tmp` and `sb_tmp` are 32-byte arrays.
        unsafe {
            _mm256_storeu_si256(sa_tmp.as_mut_ptr() as *mut __m256i, s_a);
            _mm256_storeu_si256(sb_tmp.as_mut_ptr() as *mut __m256i, s_b);
        }
        states[0] = sa_tmp[0];
        states[4] = sa_tmp[1];
        states[1] = sa_tmp[2];
        states[5] = sa_tmp[3];
        states[2] = sa_tmp[4];
        states[6] = sa_tmp[5];
        states[3] = sa_tmp[6];
        states[7] = sa_tmp[7];
        states[8] = sb_tmp[0];
        states[12] = sb_tmp[1];
        states[9] = sb_tmp[2];
        states[13] = sb_tmp[3];
        states[10] = sb_tmp[4];
        states[14] = sb_tmp[5];
        states[11] = sb_tmp[6];
        states[15] = sb_tmp[7];
        base
    }

    #[inline(never)]
    pub(super) fn decode_8way_groups_avx2(
        stream: &[u8],
        lut: &[u32; PROB_SCALE as usize],
        splits: &[SplitPoint; MAX_SPLITS + 1],
        ranges: [(usize, usize); 8],
        outs: &mut [&mut [u8]; 8],
    ) -> Result<(), &'static str> {
        let mut lanes = [
            LaneState::new(splits, ranges[0].0, ranges[0].1),
            LaneState::new(splits, ranges[1].0, ranges[1].1),
            LaneState::new(splits, ranges[2].0, ranges[2].1),
            LaneState::new(splits, ranges[3].0, ranges[3].1),
            LaneState::new(splits, ranges[4].0, ranges[4].1),
            LaneState::new(splits, ranges[5].0, ranges[5].1),
            LaneState::new(splits, ranges[6].0, ranges[6].1),
            LaneState::new(splits, ranges[7].0, ranges[7].1),
        ];

        // The end frequencies sum to the scale iff there is no interior symbol.
        let kernel = if (lut[0] >> 20) + (lut[PROB_MASK as usize] >> 20) == PROB_SCALE {
            run_8way_chunk::<true>
        } else {
            run_8way_chunk::<false>
        };

        while lanes.iter().all(|l| l.cur_split < l.end_split) {
            let mut max_steps = usize::MAX;
            let mut min_avail = usize::MAX;
            for i in 0..8 {
                let avail_bytes = stream.len().saturating_sub(lanes[i].bpos);
                let avail_out = outs[i].len().saturating_sub(lanes[i].out_pos);
                max_steps = max_steps.min(lanes[i].rem_syms).min(avail_out);
                min_avail = min_avail.min(avail_bytes);
            }

            if max_steps >= 4 && min_avail >= 8 {
                let mut states = [0u32; 8];
                let mut bpos = [0usize; 8];
                let mut out_ptrs = [core::ptr::null_mut(); 8];
                for i in 0..8 {
                    states[i] = lanes[i].state;
                    bpos[i] = lanes[i].bpos;
                    out_ptrs[i] = outs[i][lanes[i].out_pos..].as_mut_ptr();
                }
                // SAFETY: `has_avx2()` checked by caller; `max_steps <= outs[i].len() - out_pos`
                // and `run_8way_chunk` proves `bpos[i] + 8 <= stream.len()` before every quad load.
                let done = unsafe {
                    kernel(
                        stream.as_ptr(),
                        stream.len(),
                        lut.as_ptr() as *const i32,
                        &mut states,
                        &mut bpos,
                        out_ptrs,
                        max_steps,
                    )
                };
                for i in 0..8 {
                    lanes[i].state = states[i];
                    lanes[i].bpos = bpos[i];
                    if lanes[i].bpos > lanes[i].end_bpos {
                        return Err("rans split mismatch");
                    }
                    lanes[i].rem_syms -= done;
                    lanes[i].out_pos += done;
                }
            } else {
                let mut drained = false;
                for i in 0..8 {
                    if lanes[i].rem_syms > 0
                        && (lanes[i].rem_syms < 4 || stream.len().saturating_sub(lanes[i].bpos) < 8)
                    {
                        lanes[i].drain_current_split(stream, lut, outs[i])?;
                        drained = true;
                    }
                }
                if !drained {
                    break;
                }
            }

            for lane in &mut lanes {
                if lane.rem_syms == 0 {
                    lane.check_and_advance(splits)?;
                }
            }
        }

        for i in 0..8 {
            lanes[i].finish_remaining(stream, lut, splits, outs[i])?;
        }
        Ok(())
    }

    #[inline(never)]
    pub(super) fn decode_16way_groups_avx2(
        stream: &[u8],
        lut: &[u32; PROB_SCALE as usize],
        splits: &[SplitPoint; MAX_SPLITS + 1],
        ranges: [(usize, usize); 16],
        outs: &mut [&mut [u8]; 16],
    ) -> Result<(), &'static str> {
        let mut lanes = [LaneState::new(splits, ranges[0].0, ranges[0].1); 16];
        for i in 1..16 {
            lanes[i] = LaneState::new(splits, ranges[i].0, ranges[i].1);
        }

        // The end frequencies sum to the scale iff there is no interior symbol.
        let kernel = if (lut[0] >> 20) + (lut[PROB_MASK as usize] >> 20) == PROB_SCALE {
            run_16way_chunk::<true>
        } else {
            run_16way_chunk::<false>
        };

        while lanes.iter().all(|l| l.cur_split < l.end_split) {
            let mut max_steps = usize::MAX;
            let mut min_avail = usize::MAX;
            for i in 0..16 {
                let avail_bytes = stream.len().saturating_sub(lanes[i].bpos);
                let avail_out = outs[i].len().saturating_sub(lanes[i].out_pos);
                max_steps = max_steps.min(lanes[i].rem_syms).min(avail_out);
                min_avail = min_avail.min(avail_bytes);
            }

            if max_steps >= 4 && min_avail >= 8 {
                let mut states = [0u32; 16];
                let mut bpos = [0usize; 16];
                let mut out_ptrs = [core::ptr::null_mut(); 16];
                for i in 0..16 {
                    states[i] = lanes[i].state;
                    bpos[i] = lanes[i].bpos;
                    out_ptrs[i] = outs[i][lanes[i].out_pos..].as_mut_ptr();
                }
                // SAFETY: `has_avx2()` checked by caller; `max_steps <= outs[i].len() - out_pos`
                // and `run_16way_chunk` proves `bpos[i] + 8 <= stream.len()` before every quad load.
                let done = unsafe {
                    kernel(
                        stream.as_ptr(),
                        stream.len(),
                        lut.as_ptr() as *const i32,
                        &mut states,
                        &mut bpos,
                        out_ptrs,
                        max_steps,
                    )
                };
                for i in 0..16 {
                    lanes[i].state = states[i];
                    lanes[i].bpos = bpos[i];
                    if lanes[i].bpos > lanes[i].end_bpos {
                        return Err("rans split mismatch");
                    }
                    lanes[i].rem_syms -= done;
                    lanes[i].out_pos += done;
                }
            } else {
                let mut drained = false;
                for i in 0..16 {
                    if lanes[i].rem_syms > 0
                        && (lanes[i].rem_syms < 4 || stream.len().saturating_sub(lanes[i].bpos) < 8)
                    {
                        lanes[i].drain_current_split(stream, lut, outs[i])?;
                        drained = true;
                    }
                }
                if !drained {
                    break;
                }
            }

            for lane in &mut lanes {
                if lane.rem_syms == 0 {
                    lane.check_and_advance(splits)?;
                }
            }
        }

        for i in 0..16 {
            lanes[i].finish_remaining(stream, lut, splits, outs[i])?;
        }
        Ok(())
    }
}

// Note on `wasm32` (`+simd128`): benchmarked 4-lane `v128` kernels for both Mode 0 (`u8x16_swizzle`
// renorm) and Recoil `S >= 4` on Node v22 / V8 (`wasm-opt -O3 --enable-simd`). Because WASM SIMD128
// has no hardware gather instruction, 4x lane extracts + 4x lane inserts per step make `v128` slower
// than scalar (Mode 0: 423 vs 695 MiB/s; Recoil S=16: 563-586 vs 604 MiB/s) while adding ~7 KB to
// `.wasm`, so `wasm32` intentionally retains the faster zero-`unsafe` scalar path.

/// Decode merged lane groups `grp_start..grp_end` (out of `total_groups` groups partitioning
/// `0..num_splits`) serially into `out`, running AVX2 16/8-way SIMD batches when enabled
/// and available, and 4-way / 2-way branchless scalar ILP for smaller group batches.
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
        (
            (g * num_splits) / total_groups,
            ((g + 1) * num_splits) / total_groups,
        )
    };

    let mut g = grp_start;

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if grp_end - g >= 8 && has_avx2() {
        while g + 16 <= grp_end {
            let batch_syms = splits[split_range(g + 15).1].sym - splits[split_range(g).0].sym;
            if batch_syms < 16 * AVX2_MIN_GROUP_SYMS {
                break;
            }
            let mut ranges = [(0usize, 0usize); 16];
            for (i, slot) in ranges.iter_mut().enumerate() {
                *slot = split_range(g + i);
            }
            let (o0, rest) = out.split_at_mut(splits[ranges[0].1].sym - splits[ranges[0].0].sym);
            let (o1, rest) = rest.split_at_mut(splits[ranges[1].1].sym - splits[ranges[1].0].sym);
            let (o2, rest) = rest.split_at_mut(splits[ranges[2].1].sym - splits[ranges[2].0].sym);
            let (o3, rest) = rest.split_at_mut(splits[ranges[3].1].sym - splits[ranges[3].0].sym);
            let (o4, rest) = rest.split_at_mut(splits[ranges[4].1].sym - splits[ranges[4].0].sym);
            let (o5, rest) = rest.split_at_mut(splits[ranges[5].1].sym - splits[ranges[5].0].sym);
            let (o6, rest) = rest.split_at_mut(splits[ranges[6].1].sym - splits[ranges[6].0].sym);
            let (o7, rest) = rest.split_at_mut(splits[ranges[7].1].sym - splits[ranges[7].0].sym);
            let (o8, rest) = rest.split_at_mut(splits[ranges[8].1].sym - splits[ranges[8].0].sym);
            let (o9, rest) = rest.split_at_mut(splits[ranges[9].1].sym - splits[ranges[9].0].sym);
            let (o10, rest) =
                rest.split_at_mut(splits[ranges[10].1].sym - splits[ranges[10].0].sym);
            let (o11, rest) =
                rest.split_at_mut(splits[ranges[11].1].sym - splits[ranges[11].0].sym);
            let (o12, rest) =
                rest.split_at_mut(splits[ranges[12].1].sym - splits[ranges[12].0].sym);
            let (o13, rest) =
                rest.split_at_mut(splits[ranges[13].1].sym - splits[ranges[13].0].sym);
            let (o14, rest) =
                rest.split_at_mut(splits[ranges[14].1].sym - splits[ranges[14].0].sym);
            let (o15, rest) =
                rest.split_at_mut(splits[ranges[15].1].sym - splits[ranges[15].0].sym);
            let mut outs = [
                o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
            ];
            avx2::decode_16way_groups_avx2(stream, lut, splits, ranges, &mut outs)?;
            out = rest;
            g += 16;
        }

        while g + 8 <= grp_end {
            let batch_syms = splits[split_range(g + 7).1].sym - splits[split_range(g).0].sym;
            if batch_syms < 8 * AVX2_MIN_GROUP_SYMS {
                break;
            }
            let mut ranges = [(0usize, 0usize); 8];
            for (i, slot) in ranges.iter_mut().enumerate() {
                *slot = split_range(g + i);
            }
            let (o0, rest) = out.split_at_mut(splits[ranges[0].1].sym - splits[ranges[0].0].sym);
            let (o1, rest) = rest.split_at_mut(splits[ranges[1].1].sym - splits[ranges[1].0].sym);
            let (o2, rest) = rest.split_at_mut(splits[ranges[2].1].sym - splits[ranges[2].0].sym);
            let (o3, rest) = rest.split_at_mut(splits[ranges[3].1].sym - splits[ranges[3].0].sym);
            let (o4, rest) = rest.split_at_mut(splits[ranges[4].1].sym - splits[ranges[4].0].sym);
            let (o5, rest) = rest.split_at_mut(splits[ranges[5].1].sym - splits[ranges[5].0].sym);
            let (o6, rest) = rest.split_at_mut(splits[ranges[6].1].sym - splits[ranges[6].0].sym);
            let (o7, rest) = rest.split_at_mut(splits[ranges[7].1].sym - splits[ranges[7].0].sym);
            let mut outs = [o0, o1, o2, o3, o4, o5, o6, o7];
            avx2::decode_8way_groups_avx2(stream, lut, splits, ranges, &mut outs)?;
            out = rest;
            g += 8;
        }
    }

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
    #[allow(unused_variables)] allow_parallel: bool,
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
    let active_used = &hdr.used[..hdr.n_syms];

    if mode == 0 {
        if out_len < COMPACT_LUT_THRESHOLD {
            let sym_lut = build_compact_sym_lut(&hdr.info, active_used);
            return decode_mode_rans4_compact(
                src,
                body_pos,
                out_len,
                hdr.max_freq,
                &sym_lut,
                &hdr.info,
            );
        }
        let lut = build_decode_lut(&hdr.info, active_used);
        return decode_mode_rans4(src, body_pos, out_len, hdr.max_freq, &lut);
    }

    let lut = build_decode_lut(&hdr.info, active_used);
    let parsed = parse_recoil_table(src, body_pos, usize::from(mode), out_len)?;
    check_entropy_len_bound(out_len, parsed.stream.len() >> 1, 4, hdr.max_freq)?;

    let num_splits = parsed.num_splits;
    #[cfg(feature = "parallel")]
    let par_threads = if allow_parallel && out_len >= PARALLEL_DECODE_THRESHOLD {
        rayon::current_num_threads().max(1)
    } else {
        1
    };
    #[cfg(not(feature = "parallel"))]
    let par_threads = 1usize;

    let active_groups = match explicit_max_splits {
        Some(m) => m.min(MAX_SPLITS).min(num_splits),
        None => {
            if par_threads >= 2 {
                num_splits
            } else {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    avx2_target_groups(out_len, num_splits)
                }
                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                {
                    4usize.min(num_splits)
                }
            }
        }
    };

    let mut out = vec![0u8; out_len];

    #[cfg(feature = "parallel")]
    if par_threads >= 2 && active_groups >= 2 {
        let max_tasks_by_size = (out_len / PARALLEL_DECODE_THRESHOLD).max(1);
        let num_tasks = par_threads.min(active_groups).min(max_tasks_by_size);
        if num_tasks >= 2 {
            use rayon::prelude::*;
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

/// Decode a Recoil rANS stream of exact output length `out_len` strictly on the calling thread
/// (no internal Rayon fan-out), using AVX2 8/16-way SIMD or 4-way u64-batched scalar ILP.
/// Used by outer parallel decoders (per-attribute / per-primitive fan-out) to eliminate nested
/// Rayon oversubscription and keep each thread's 16 KiB rANS LUT hot in L1d.
pub(crate) fn decode_rans_recoil_serial(
    src: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, &'static str> {
    decode_recoil_internal(src, out_len, None, false)
}

/// Decode a Recoil rANS stream of exact output length `out_len`.
///
/// Automatically uses Rayon multi-threaded decoding across splits when compiled with
/// `#[cfg(feature = "parallel")]` on multi-split streams `>= 16 KiB`, and falls back to
/// branchless 4-way scalar ILP on single-core / `wasm32` / default `no_std` builds.
pub fn decode_rans_recoil(src: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    decode_recoil_internal(src, out_len, None, true)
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
    decode_recoil_internal(src, out_len, Some(max_splits), true)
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

    #[test]
    fn block_and_lut_threshold_boundaries_roundtrip() {
        // Exercise exact boundaries of the 64-byte Mode 0 block, 128-byte Recoil block,
        // 256-byte stack encode fast path, and 4096-byte compact-vs-full LUT switch.
        for len in [63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097] {
            let data = gen_skewed(len);
            let enc = encode_rans_recoil(&data, RecoilConfig::auto());
            assert_eq!(
                decode_rans_recoil(&enc, len).unwrap(),
                data,
                "mode0 len={len}"
            );
            // Also verify Recoil multi-split around the 128-symbol block boundary.
            if len >= 127 {
                let enc4 = encode_rans_recoil(&data, RecoilConfig::splits(4));
                for active in [1, 2, 4] {
                    assert_eq!(
                        decode_rans_recoil_with_splits(&enc4, len, active).unwrap(),
                        data,
                        "recoil4 len={len} active={active}"
                    );
                }
            }
        }

        // Verify mulhi reciprocal in build_enc_tables matches exact `cur / total` at extremes.
        for total in [2u64, 3, 7, 17, 255, 256, 4095, 4096, 4097, 65_535, 1 << 24] {
            let recip = (1u128 << 64).div_ceil(u128::from(total));
            for mult in [0u64, 1, 2, 2047, 4094, 4095] {
                for rem_off in [0u64, 1, total / 2, total - 1] {
                    let cur = mult * total + rem_off;
                    let fast = ((u128::from(cur) * recip) >> 64) as u32;
                    let exact = (cur / total) as u32;
                    assert_eq!(fast, exact, "total={total} cur={cur}");
                }
            }
        }
    }

    #[test]
    fn binary_recoil_simd_parity() {
        // Nonzero, nonadjacent symbols exercise both packed intercepts,
        // including the last slot of a skewed two-symbol CDF.
        for period in [2, 3, 113] {
            let data: Vec<u8> = (0..131_089)
                .map(|i| if i % period == 0 { 253 } else { 17 })
                .collect();
            for splits in [8, 16] {
                let enc = encode_rans_recoil(&data, RecoilConfig::splits(splits));
                assert_eq!(decode_rans_recoil_serial(&enc, data.len()).unwrap(), data);
                assert!(decode_rans_recoil_serial(&enc[..enc.len() - 2], data.len()).is_err());
            }
        }
    }

    #[test]
    fn simd_and_scalar_bit_exact_parity_all_sizes_and_splits() {
        // Explicit scalar-only reference decode (bypasses SIMD dispatch by calling 4-way/2-way/1-way).
        fn decode_scalar_ref(src: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
            if out_len == 0 {
                return if src.is_empty() {
                    Ok(Vec::new())
                } else {
                    Err("rans trailing")
                };
            }
            let hdr = parse_freq_header(src)?;
            if let Some(sym) = hdr.single_sym {
                return if hdr.pos == src.len() {
                    Ok(vec![sym; out_len])
                } else {
                    Err("rans trailing")
                };
            }
            if hdr.pos >= src.len() {
                return Err("rans hdr");
            }
            let mode = src[hdr.pos];
            let body_pos = hdr.pos + 1;
            let lut = build_decode_lut(&hdr.info, &hdr.used[..hdr.n_syms]);
            if mode == 0 {
                return decode_mode_rans4(src, body_pos, out_len, hdr.max_freq, &lut);
            }
            let parsed = parse_recoil_table(src, body_pos, usize::from(mode), out_len)?;
            let mut out = vec![0u8; out_len];
            decode_1way_group(
                parsed.stream,
                &lut,
                &parsed.splits,
                0,
                parsed.num_splits,
                &mut out,
            )?;
            Ok(out)
        }

        // Empty + tiny 1..=64 B
        let enc_empty = encode_rans_recoil(&[], RecoilConfig::auto());
        assert_eq!(decode_rans_recoil(&enc_empty, 0).unwrap(), Vec::<u8>::new());
        for len in 1..=64usize {
            let data = gen_skewed(len);
            for splits in [1u8, 2, 4, 8, 16] {
                let enc = encode_rans_recoil(&data, RecoilConfig::splits(splits));
                let scalar = decode_scalar_ref(&enc, len).unwrap();
                assert_eq!(scalar, data);
                assert_eq!(decode_rans_recoil(&enc, len).unwrap(), scalar);
                for active in [1usize, 2, 4, 8, 16] {
                    assert_eq!(
                        decode_rans_recoil_with_splits(&enc, len, active).unwrap(),
                        scalar,
                        "tiny len={len} splits={splits} active={active}"
                    );
                }
            }
        }

        // Medium (16..64 KiB) + large (>= 256 KiB, incl. non-power-of-two tail lengths) skewed & uniform.
        let cases: [(&str, Vec<u8>); 7] = [
            ("med_16k_skew", gen_skewed(16 * 1024)),
            ("med_24k_unif", gen_uniform(24 * 1024 + 7)),
            ("med_64k_skew", gen_skewed(64 * 1024)),
            ("large_256k_skew", gen_skewed(256 * 1024)),
            ("large_256k_unif", gen_uniform(256 * 1024)),
            ("large_odd_skew", gen_skewed(262_147)),
            ("large_odd_unif", gen_uniform(270_003)),
        ];
        for (label, data) in &cases {
            for splits in [1u8, 2, 4, 8, 16] {
                let enc = encode_rans_recoil(data, RecoilConfig::splits(splits));
                let scalar = decode_scalar_ref(&enc, data.len()).unwrap();
                assert_eq!(&scalar, data, "scalar ref failed on {label} S={splits}");
                assert_eq!(
                    decode_rans_recoil(&enc, data.len()).unwrap(),
                    scalar,
                    "default decode mismatch on {label} S={splits}"
                );
                for active in [1usize, 2, 4, 8, 16] {
                    let dec = decode_rans_recoil_with_splits(&enc, data.len(), active).unwrap();
                    assert_eq!(
                        dec, scalar,
                        "active={active} mismatch on {label} S={splits}"
                    );
                }
            }
        }

        // Adversarial truncated & corrupted inputs across 8-lane and 16-lane AVX2 entry points.
        let large = gen_skewed(256 * 1024 + 13);
        let enc16 = encode_rans_recoil(&large, RecoilConfig::splits(16));
        let info = inspect_recoil(&enc16, large.len()).unwrap();
        assert_eq!(info.num_splits, 16);
        // Truncate across stream body and split boundaries.
        for cut in [
            0,
            1,
            31,
            32,
            enc16.len() / 4,
            enc16.len() / 2,
            enc16.len() - 64,
            enc16.len() - 4,
            enc16.len() - 2,
            enc16.len() - 1,
        ] {
            for active in [1usize, 4, 8, 16] {
                assert!(
                    decode_rans_recoil_with_splits(&enc16[..cut], large.len(), active).is_err(),
                    "truncated cut={cut} active={active} unexpectedly succeeded"
                );
            }
        }
        // Flip bytes across stream payload (beginning, middle, end) -> must error cleanly, never panic.
        let hdr = parse_freq_header(&enc16).unwrap();
        let payload_start = hdr.pos + 5 + info.split_table_bytes;
        for off in [
            payload_start,
            payload_start + 17,
            (payload_start + enc16.len()) / 2,
            enc16.len() - 3,
            enc16.len() - 1,
        ] {
            let mut bad = enc16.clone();
            bad[off] ^= 0x80;
            for active in [4usize, 8, 16] {
                assert!(
                    decode_rans_recoil_with_splits(&bad, large.len(), active).is_err(),
                    "corrupted payload off={off} active={active} unexpectedly succeeded"
                );
            }
        }
    }

    #[test]
    fn avx2_dispatch_threshold_boundaries_and_high_compression_parity() {
        // Exercise exact boundary lengths around 32 KiB (organic_skinned lanes),
        // 8 * AVX2_MIN_GROUP_SYMS (64 KiB), 16 * AVX2_MIN_GROUP_SYMS (128 KiB),
        // and 160 KiB (voxel_palette lanes), across 1/2/4/8/16 splits.
        let boundary_lens = [
            32 * 1024 - 1,
            32 * 1024,
            32 * 1024 + 1,
            64 * 1024 - 1,
            64 * 1024,
            64 * 1024 + 1,
            128 * 1024 - 1,
            128 * 1024,
            128 * 1024 + 1,
            160_000,
        ];

        for &len in &boundary_lens {
            for (kind, data) in [("skewed", gen_skewed(len)), ("uniform", gen_uniform(len))] {
                for splits in [1u8, 4, 8, 16] {
                    let enc = encode_rans_recoil(&data, RecoilConfig::splits(splits));
                    let serial = decode_rans_recoil_serial(&enc, len).unwrap();
                    assert_eq!(
                        serial, data,
                        "serial mismatch kind={kind} len={len} S={splits}"
                    );
                    let default_dec = decode_rans_recoil(&enc, len).unwrap();
                    assert_eq!(
                        default_dec, data,
                        "default mismatch kind={kind} len={len} S={splits}"
                    );
                    for active in [1usize, 2, 4, 8, 16] {
                        let dec = decode_rans_recoil_with_splits(&enc, len, active).unwrap();
                        assert_eq!(
                            dec, data,
                            "active={active} mismatch kind={kind} len={len} S={splits}"
                        );
                    }
                }
            }
        }

        // High-compression (~30x) 131 KiB + 160 KiB streams (JOINTS_0 / voxel_palette profile)
        // where compressed bytes per split are small relative to output symbols.
        for len in [128 * 1024, 160_000] {
            let mut sparse = vec![0u8; len];
            let mut x = 0xCAFE_BABEu32;
            for i in (0..len).step_by(37) {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                sparse[i] = ((x >> 24) & 0x0F) as u8;
            }
            let enc16 = encode_rans_recoil(&sparse, RecoilConfig::splits(16));
            assert!(enc16.len() < len / 8, "expected high compression");
            assert_eq!(decode_rans_recoil_serial(&enc16, len).unwrap(), sparse);
            for active in [1usize, 2, 4, 8, 16] {
                assert_eq!(
                    decode_rans_recoil_with_splits(&enc16, len, active).unwrap(),
                    sparse,
                    "sparse len={len} active={active}"
                );
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn avx2_direct_kernels_tiny_to_large_and_corruption() {
        if !has_avx2() {
            return;
        }
        // Directly invoke `decode_8way_groups_avx2` and `decode_16way_groups_avx2` across tiny,
        // sub-threshold, high-compression, and above-threshold streams to prove kernel exactness
        // independent of the dispatch threshold.
        for len in [
            32usize,
            63,
            64,
            65,
            127,
            128,
            129,
            1023,
            4097,
            32 * 1024 + 3,
        ] {
            let data = gen_skewed(len);
            for splits_req in [8u8, 16] {
                let enc = encode_rans_recoil(&data, RecoilConfig::splits(splits_req));
                let hdr = parse_freq_header(&enc).unwrap();
                let mode = enc[hdr.pos];
                if mode == 0 {
                    continue;
                }
                let lut = build_decode_lut(&hdr.info, &hdr.used[..hdr.n_syms]);
                let parsed = parse_recoil_table(&enc, hdr.pos + 1, usize::from(mode), len).unwrap();

                if parsed.num_splits >= 8 {
                    let mut out8 = vec![0u8; len];
                    let mut ranges = [(0usize, 0usize); 8];
                    for (i, slot) in ranges.iter_mut().enumerate() {
                        *slot = (
                            (i * parsed.num_splits) / 8,
                            ((i + 1) * parsed.num_splits) / 8,
                        );
                    }
                    let rest = out8.as_mut_slice();
                    let (o0, rest) = rest.split_at_mut(
                        parsed.splits[ranges[0].1].sym - parsed.splits[ranges[0].0].sym,
                    );
                    let (o1, rest) = rest.split_at_mut(
                        parsed.splits[ranges[1].1].sym - parsed.splits[ranges[1].0].sym,
                    );
                    let (o2, rest) = rest.split_at_mut(
                        parsed.splits[ranges[2].1].sym - parsed.splits[ranges[2].0].sym,
                    );
                    let (o3, rest) = rest.split_at_mut(
                        parsed.splits[ranges[3].1].sym - parsed.splits[ranges[3].0].sym,
                    );
                    let (o4, rest) = rest.split_at_mut(
                        parsed.splits[ranges[4].1].sym - parsed.splits[ranges[4].0].sym,
                    );
                    let (o5, rest) = rest.split_at_mut(
                        parsed.splits[ranges[5].1].sym - parsed.splits[ranges[5].0].sym,
                    );
                    let (o6, o7) = rest.split_at_mut(
                        parsed.splits[ranges[6].1].sym - parsed.splits[ranges[6].0].sym,
                    );
                    let mut outs = [o0, o1, o2, o3, o4, o5, o6, o7];
                    avx2::decode_8way_groups_avx2(
                        parsed.stream,
                        &lut,
                        &parsed.splits,
                        ranges,
                        &mut outs,
                    )
                    .unwrap();
                    assert_eq!(out8, data, "direct 8-way mismatch len={len}");
                }

                if parsed.num_splits == 16 {
                    let mut out16 = vec![0u8; len];
                    let mut ranges = [(0usize, 0usize); 16];
                    for (i, slot) in ranges.iter_mut().enumerate() {
                        *slot = (i, i + 1);
                    }
                    let rest = out16.as_mut_slice();
                    let (o0, rest) = rest.split_at_mut(parsed.splits[1].sym - parsed.splits[0].sym);
                    let (o1, rest) = rest.split_at_mut(parsed.splits[2].sym - parsed.splits[1].sym);
                    let (o2, rest) = rest.split_at_mut(parsed.splits[3].sym - parsed.splits[2].sym);
                    let (o3, rest) = rest.split_at_mut(parsed.splits[4].sym - parsed.splits[3].sym);
                    let (o4, rest) = rest.split_at_mut(parsed.splits[5].sym - parsed.splits[4].sym);
                    let (o5, rest) = rest.split_at_mut(parsed.splits[6].sym - parsed.splits[5].sym);
                    let (o6, rest) = rest.split_at_mut(parsed.splits[7].sym - parsed.splits[6].sym);
                    let (o7, rest) = rest.split_at_mut(parsed.splits[8].sym - parsed.splits[7].sym);
                    let (o8, rest) = rest.split_at_mut(parsed.splits[9].sym - parsed.splits[8].sym);
                    let (o9, rest) =
                        rest.split_at_mut(parsed.splits[10].sym - parsed.splits[9].sym);
                    let (o10, rest) =
                        rest.split_at_mut(parsed.splits[11].sym - parsed.splits[10].sym);
                    let (o11, rest) =
                        rest.split_at_mut(parsed.splits[12].sym - parsed.splits[11].sym);
                    let (o12, rest) =
                        rest.split_at_mut(parsed.splits[13].sym - parsed.splits[12].sym);
                    let (o13, rest) =
                        rest.split_at_mut(parsed.splits[14].sym - parsed.splits[13].sym);
                    let (o14, o15) =
                        rest.split_at_mut(parsed.splits[15].sym - parsed.splits[14].sym);
                    let mut outs = [
                        o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
                    ];
                    avx2::decode_16way_groups_avx2(
                        parsed.stream,
                        &lut,
                        &parsed.splits,
                        ranges,
                        &mut outs,
                    )
                    .unwrap();
                    assert_eq!(out16, data, "direct 16-way mismatch len={len}");
                }
            }
        }

        // Corrupted payload must return Err (never panic/OOB) on direct 8-way and 16-way kernels.
        let len = 32 * 1024;
        let data = gen_skewed(len);
        let enc16 = encode_rans_recoil(&data, RecoilConfig::splits(16));
        let hdr = parse_freq_header(&enc16).unwrap();
        let lut = build_decode_lut(&hdr.info, &hdr.used[..hdr.n_syms]);
        let info = inspect_recoil(&enc16, len).unwrap();
        let payload_start = hdr.pos + 5 + info.split_table_bytes;
        for off in [
            payload_start,
            (payload_start + enc16.len()) / 2,
            enc16.len() - 2,
        ] {
            let mut bad = enc16.clone();
            bad[off] ^= 0xFF;
            let parsed = parse_recoil_table(&bad, hdr.pos + 1, 16, len).unwrap();

            let mut out8 = vec![0u8; len];
            let mut r8 = [(0usize, 0usize); 8];
            for (i, slot) in r8.iter_mut().enumerate() {
                *slot = (i * 2, (i + 1) * 2);
            }
            let rest = out8.as_mut_slice();
            let (o0, rest) = rest.split_at_mut(parsed.splits[2].sym - parsed.splits[0].sym);
            let (o1, rest) = rest.split_at_mut(parsed.splits[4].sym - parsed.splits[2].sym);
            let (o2, rest) = rest.split_at_mut(parsed.splits[6].sym - parsed.splits[4].sym);
            let (o3, rest) = rest.split_at_mut(parsed.splits[8].sym - parsed.splits[6].sym);
            let (o4, rest) = rest.split_at_mut(parsed.splits[10].sym - parsed.splits[8].sym);
            let (o5, rest) = rest.split_at_mut(parsed.splits[12].sym - parsed.splits[10].sym);
            let (o6, o7) = rest.split_at_mut(parsed.splits[14].sym - parsed.splits[12].sym);
            let mut outs8 = [o0, o1, o2, o3, o4, o5, o6, o7];
            assert!(
                avx2::decode_8way_groups_avx2(parsed.stream, &lut, &parsed.splits, r8, &mut outs8)
                    .is_err(),
                "direct 8-way accepted corrupted byte at {off}"
            );

            let mut out16 = vec![0u8; len];
            let mut r16 = [(0usize, 0usize); 16];
            for (i, slot) in r16.iter_mut().enumerate() {
                *slot = (i, i + 1);
            }
            let rest = out16.as_mut_slice();
            let (o0, rest) = rest.split_at_mut(parsed.splits[1].sym - parsed.splits[0].sym);
            let (o1, rest) = rest.split_at_mut(parsed.splits[2].sym - parsed.splits[1].sym);
            let (o2, rest) = rest.split_at_mut(parsed.splits[3].sym - parsed.splits[2].sym);
            let (o3, rest) = rest.split_at_mut(parsed.splits[4].sym - parsed.splits[3].sym);
            let (o4, rest) = rest.split_at_mut(parsed.splits[5].sym - parsed.splits[4].sym);
            let (o5, rest) = rest.split_at_mut(parsed.splits[6].sym - parsed.splits[5].sym);
            let (o6, rest) = rest.split_at_mut(parsed.splits[7].sym - parsed.splits[6].sym);
            let (o7, rest) = rest.split_at_mut(parsed.splits[8].sym - parsed.splits[7].sym);
            let (o8, rest) = rest.split_at_mut(parsed.splits[9].sym - parsed.splits[8].sym);
            let (o9, rest) = rest.split_at_mut(parsed.splits[10].sym - parsed.splits[9].sym);
            let (o10, rest) = rest.split_at_mut(parsed.splits[11].sym - parsed.splits[10].sym);
            let (o11, rest) = rest.split_at_mut(parsed.splits[12].sym - parsed.splits[11].sym);
            let (o12, rest) = rest.split_at_mut(parsed.splits[13].sym - parsed.splits[12].sym);
            let (o13, rest) = rest.split_at_mut(parsed.splits[14].sym - parsed.splits[13].sym);
            let (o14, o15) = rest.split_at_mut(parsed.splits[15].sym - parsed.splits[14].sym);
            let mut outs16 = [
                o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
            ];
            assert!(
                avx2::decode_16way_groups_avx2(
                    parsed.stream,
                    &lut,
                    &parsed.splits,
                    r16,
                    &mut outs16
                )
                .is_err(),
                "direct 16-way accepted corrupted byte at {off}"
            );
        }
    }
}
