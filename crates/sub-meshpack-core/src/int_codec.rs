//! Unified integer stream codec: BP128, StreamVByte, and byte-lane Recoil rANS.
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::rans::{decode_rans_recoil, encode_rans_recoil, RecoilConfig};
use alloc::vec::Vec;

pub const MAX_ELEMS: usize = 64_000_000;

pub const INT_BP128: u8 = 0;
pub const INT_STREAM_VBYTE: u8 = 1;
pub const INT_LANE_RANS4: u8 = 2;

const PREALLOC_CAP: usize = 1 << 18;

/// Control byte -> total data bytes for 4 StreamVByte integers (`4..=16`).
static SVB_LEN_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut c = 0usize;
    while c < 256 {
        let l0 = (c & 3) + 1;
        let l1 = ((c >> 2) & 3) + 1;
        let l2 = ((c >> 4) & 3) + 1;
        let l3 = ((c >> 6) & 3) + 1;
        lut[c] = (l0 + l1 + l2 + l3) as u8;
        c += 1;
    }
    lut
};

const U32_MASKS: [u32; 4] = [0x0000_00FF, 0x0000_FFFF, 0x00FF_FFFF, 0xFFFF_FFFF];
const U16_MASKS: [u16; 2] = [0x00FF, 0xFFFF];

#[inline]
pub fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
pub fn unzigzag_u32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

#[inline]
pub fn write_u16_le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u32_le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64_le(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn read_u16_le(b: &[u8], i: &mut usize) -> Result<u16, &'static str> {
    let end = i.checked_add(2).ok_or("eof")?;
    if end > b.len() {
        return Err("eof");
    }
    let v = u16::from_le_bytes([b[*i], b[*i + 1]]);
    *i = end;
    Ok(v)
}

#[inline]
pub fn read_u32_le(b: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    let end = i.checked_add(4).ok_or("eof")?;
    if end > b.len() {
        return Err("eof");
    }
    let v = u32::from_le_bytes(b[*i..end].try_into().unwrap());
    *i = end;
    Ok(v)
}

#[inline]
pub fn read_u64_le(b: &[u8], i: &mut usize) -> Result<u64, &'static str> {
    let end = i.checked_add(8).ok_or("eof")?;
    if end > b.len() {
        return Err("eof");
    }
    let v = u64::from_le_bytes(b[*i..end].try_into().unwrap());
    *i = end;
    Ok(v)
}

#[inline]
fn read_u8(b: &[u8], i: &mut usize) -> Result<u8, &'static str> {
    let end = i.checked_add(1).ok_or("eof")?;
    if end > b.len() {
        return Err("eof");
    }
    let v = b[*i];
    *i = end;
    Ok(v)
}

#[inline]
fn bit_width_u16(v: u16) -> u8 {
    (16 - v.leading_zeros()) as u8
}

#[inline]
fn bit_width_u32(v: u32) -> u8 {
    (32 - v.leading_zeros()) as u8
}

pub(crate) enum LaneBuf<'a> {
    Raw(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> LaneBuf<'a> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            LaneBuf::Raw(s) => s,
            LaneBuf::Owned(v) => v.as_slice(),
        }
    }
}

/// Decoded `u16` stream view that keeps byte-lane rANS lanes unfused so callers
/// can merge lanes directly into their prediction-unwrap pass with zero
/// intermediate `Vec<u16>` allocation.
pub(crate) enum DecodedU16s<'a> {
    Vec(Vec<u16>),
    Lane1(LaneBuf<'a>),
    Lane2(LaneBuf<'a>, LaneBuf<'a>),
}

// ---------------------------------------------------------------------------
// BP128 (128-element blocks with per-block bit-width)
// ---------------------------------------------------------------------------

fn encode_bp128_u16(vals: &[u16]) -> Vec<u8> {
    let nblocks = vals.len().div_ceil(128);
    let mut widths = Vec::with_capacity(nblocks);
    let mut total_data = 0usize;
    for blk in vals.chunks(128) {
        let mut max_v = 0u16;
        for &v in blk {
            max_v |= v;
        }
        let b = bit_width_u16(max_v);
        widths.push(b);
        total_data += (blk.len() * usize::from(b)).div_ceil(8);
    }

    let mut out = Vec::with_capacity(1 + nblocks + total_data);
    out.push(INT_BP128);
    out.extend_from_slice(&widths);

    for (blk, &b) in vals.chunks(128).zip(widths.iter()) {
        match b {
            0 => {}
            8 => {
                for &v in blk {
                    out.push(v as u8);
                }
            }
            16 => {
                for &v in blk {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                let bw = u32::from(b);
                let mut acc = 0u64;
                let mut bits = 0u32;
                for &v in blk {
                    acc |= u64::from(v) << bits;
                    bits += bw;
                    while bits >= 8 {
                        out.push(acc as u8);
                        acc >>= 8;
                        bits -= 8;
                    }
                }
                if bits > 0 {
                    out.push(acc as u8);
                }
            }
        }
    }
    out
}

fn decode_bp128_u16(data: &[u8], i: &mut usize, count: usize) -> Result<Vec<u16>, &'static str> {
    let nblocks = count.div_ceil(128);
    let hdr_end = i.checked_add(nblocks).ok_or("bp128 hdr")?;
    if hdr_end > data.len() {
        return Err("bp128 hdr");
    }
    let widths = &data[*i..hdr_end];

    let mut total_data = 0usize;
    let mut rem = count;
    for &b in widths {
        if b > 16 {
            return Err("bp128 width");
        }
        let blk_len = rem.min(128);
        rem -= blk_len;
        let blk_bytes = (blk_len * usize::from(b)).div_ceil(8);
        total_data = total_data.checked_add(blk_bytes).ok_or("bp128 len")?;
    }

    let data_end = hdr_end.checked_add(total_data).ok_or("bp128 eof")?;
    if data_end > data.len() {
        return Err("bp128 eof");
    }

    let mut out = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut pos = hdr_end;
    let mut left = count;
    for &b in widths {
        let blk_len = left.min(128);
        left -= blk_len;
        let blk_bytes = (blk_len * usize::from(b)).div_ceil(8);
        let blk_data = &data[pos..pos + blk_bytes];
        pos += blk_bytes;

        match b {
            0 => {
                out.resize(out.len() + blk_len, 0);
            }
            8 => {
                out.extend(blk_data.iter().map(|&x| u16::from(x)));
            }
            16 => {
                out.extend(
                    blk_data
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]])),
                );
            }
            _ => {
                let bw = u32::from(b);
                let mask = (1u64 << bw) - 1;
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut bp = 0usize;
                for _ in 0..blk_len {
                    while bits < bw {
                        acc |= u64::from(blk_data[bp]) << bits;
                        bp += 1;
                        bits += 8;
                    }
                    out.push((acc & mask) as u16);
                    acc >>= bw;
                    bits -= bw;
                }
                if bp != blk_bytes || acc != 0 {
                    return Err("bp128 pad");
                }
            }
        }
    }

    *i = data_end;
    Ok(out)
}

fn encode_bp128_u32(vals: &[u32]) -> Vec<u8> {
    let nblocks = vals.len().div_ceil(128);
    let mut widths = Vec::with_capacity(nblocks);
    let mut total_data = 0usize;
    for blk in vals.chunks(128) {
        let mut max_v = 0u32;
        for &v in blk {
            max_v |= v;
        }
        let b = bit_width_u32(max_v);
        widths.push(b);
        total_data += (blk.len() * usize::from(b)).div_ceil(8);
    }

    let mut out = Vec::with_capacity(1 + nblocks + total_data);
    out.push(INT_BP128);
    out.extend_from_slice(&widths);

    for (blk, &b) in vals.chunks(128).zip(widths.iter()) {
        match b {
            0 => {}
            8 => {
                for &v in blk {
                    out.push(v as u8);
                }
            }
            16 => {
                for &v in blk {
                    out.extend_from_slice(&(v as u16).to_le_bytes());
                }
            }
            32 => {
                for &v in blk {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                let bw = u32::from(b);
                let mut acc = 0u64;
                let mut bits = 0u32;
                for &v in blk {
                    acc |= u64::from(v) << bits;
                    bits += bw;
                    while bits >= 8 {
                        out.push(acc as u8);
                        acc >>= 8;
                        bits -= 8;
                    }
                }
                if bits > 0 {
                    out.push(acc as u8);
                }
            }
        }
    }
    out
}

fn decode_bp128_u32(data: &[u8], i: &mut usize, count: usize) -> Result<Vec<u32>, &'static str> {
    let nblocks = count.div_ceil(128);
    let hdr_end = i.checked_add(nblocks).ok_or("bp128 hdr")?;
    if hdr_end > data.len() {
        return Err("bp128 hdr");
    }
    let widths = &data[*i..hdr_end];

    let mut total_data = 0usize;
    let mut rem = count;
    for &b in widths {
        if b > 32 {
            return Err("bp128 width");
        }
        let blk_len = rem.min(128);
        rem -= blk_len;
        let blk_bytes = (blk_len * usize::from(b)).div_ceil(8);
        total_data = total_data.checked_add(blk_bytes).ok_or("bp128 len")?;
    }

    let data_end = hdr_end.checked_add(total_data).ok_or("bp128 eof")?;
    if data_end > data.len() {
        return Err("bp128 eof");
    }

    let mut out = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut pos = hdr_end;
    let mut left = count;
    for &b in widths {
        let blk_len = left.min(128);
        left -= blk_len;
        let blk_bytes = (blk_len * usize::from(b)).div_ceil(8);
        let blk_data = &data[pos..pos + blk_bytes];
        pos += blk_bytes;

        match b {
            0 => {
                out.resize(out.len() + blk_len, 0);
            }
            8 => {
                out.extend(blk_data.iter().map(|&x| u32::from(x)));
            }
            16 => {
                for pair in blk_data.chunks_exact(2) {
                    out.push(u32::from(u16::from_le_bytes([pair[0], pair[1]])));
                }
            }
            32 => {
                for quad in blk_data.chunks_exact(4) {
                    out.push(u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                }
            }
            _ => {
                let bw = u32::from(b);
                let mask = (1u64 << bw) - 1;
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut bp = 0usize;
                for _ in 0..blk_len {
                    while bits < bw {
                        acc |= u64::from(blk_data[bp]) << bits;
                        bp += 1;
                        bits += 8;
                    }
                    out.push((acc & mask) as u32);
                    acc >>= bw;
                    bits -= bw;
                }
                if bp != blk_bytes || acc != 0 {
                    return Err("bp128 pad");
                }
            }
        }
    }

    *i = data_end;
    Ok(out)
}

// ---------------------------------------------------------------------------
// StreamVByte (2-bit control stream + contiguous LE data bytes)
// ---------------------------------------------------------------------------

fn encode_svb_u16(vals: &[u16]) -> Vec<u8> {
    let ctrl_len = vals.len().div_ceil(4);
    let mut out = Vec::with_capacity(1 + ctrl_len + vals.len() * 2);
    out.push(INT_STREAM_VBYTE);
    let ctrl_start = out.len();
    out.resize(ctrl_start + ctrl_len, 0);

    for (k, &v) in vals.iter().enumerate() {
        let code = u8::from(v > 0xFF);
        out[ctrl_start + (k >> 2)] |= code << ((k & 3) * 2);
        out.push(v as u8);
        if code != 0 {
            out.push((v >> 8) as u8);
        }
    }
    out
}

fn decode_svb_u16(data: &[u8], i: &mut usize, count: usize) -> Result<Vec<u16>, &'static str> {
    let ctrl_len = count.div_ceil(4);
    let ctrl_end = i.checked_add(ctrl_len).ok_or("svb ctrl")?;
    if ctrl_end > data.len() {
        return Err("svb ctrl");
    }
    let ctrl = &data[*i..ctrl_end];

    let full_groups = count / 4;
    let rem = count & 3;
    let mut total_bytes = 0usize;

    for &c in &ctrl[..full_groups] {
        if (c & 0xAA) != 0 {
            return Err("svb u16 ctrl");
        }
        total_bytes = total_bytes
            .checked_add(usize::from(SVB_LEN_LUT[c as usize]))
            .ok_or("svb len")?;
    }
    if rem != 0 {
        let c = ctrl[full_groups];
        let used_mask = (1u8 << (rem * 2)) - 1;
        if (c & !used_mask) != 0 {
            return Err("svb ctrl pad");
        }
        for s in 0..rem {
            let code = (c >> (s * 2)) & 3;
            if code >= 2 {
                return Err("svb u16 ctrl");
            }
            total_bytes = total_bytes
                .checked_add(usize::from(code) + 1)
                .ok_or("svb len")?;
        }
    }

    let data_end = ctrl_end.checked_add(total_bytes).ok_or("svb eof")?;
    if data_end > data.len() {
        return Err("svb eof");
    }

    let mut out = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut pos = ctrl_end;

    for &c in &ctrl[..full_groups] {
        let k0 = usize::from(c & 1);
        let k1 = usize::from((c >> 2) & 1);
        let k2 = usize::from((c >> 4) & 1);
        let k3 = usize::from((c >> 6) & 1);
        if pos + 9 <= data_end {
            let w0 = u16::from_le_bytes([data[pos], data[pos + 1]]) & U16_MASKS[k0];
            pos += k0 + 1;
            let w1 = u16::from_le_bytes([data[pos], data[pos + 1]]) & U16_MASKS[k1];
            pos += k1 + 1;
            let w2 = u16::from_le_bytes([data[pos], data[pos + 1]]) & U16_MASKS[k2];
            pos += k2 + 1;
            let w3 = u16::from_le_bytes([data[pos], data[pos + 1]]) & U16_MASKS[k3];
            pos += k3 + 1;
            out.extend_from_slice(&[w0, w1, w2, w3]);
        } else {
            for k in [k0, k1, k2, k3] {
                let v = if k == 0 {
                    let b = u16::from(data[pos]);
                    pos += 1;
                    b
                } else {
                    let w = u16::from_le_bytes([data[pos], data[pos + 1]]);
                    pos += 2;
                    w
                };
                out.push(v);
            }
        }
    }

    if rem != 0 {
        let c = ctrl[full_groups];
        for s in 0..rem {
            let k = (c >> (s * 2)) & 1;
            let v = if k == 0 {
                let b = u16::from(data[pos]);
                pos += 1;
                b
            } else {
                let w = u16::from_le_bytes([data[pos], data[pos + 1]]);
                pos += 2;
                w
            };
            out.push(v);
        }
    }

    debug_assert_eq!(pos, data_end);
    *i = data_end;
    Ok(out)
}

fn encode_svb_u32(vals: &[u32]) -> Vec<u8> {
    let ctrl_len = vals.len().div_ceil(4);
    let mut out = Vec::with_capacity(1 + ctrl_len + vals.len() * 2);
    out.push(INT_STREAM_VBYTE);
    let ctrl_start = out.len();
    out.resize(ctrl_start + ctrl_len, 0);

    for (k, &v) in vals.iter().enumerate() {
        let code: u8 = if v <= 0xFF {
            0
        } else if v <= 0xFFFF {
            1
        } else if v <= 0x00FF_FFFF {
            2
        } else {
            3
        };
        out[ctrl_start + (k >> 2)] |= code << ((k & 3) * 2);
        let bytes = v.to_le_bytes();
        out.extend_from_slice(&bytes[..=usize::from(code)]);
    }
    out
}

#[inline(always)]
fn read_svb_u32_scalar(data: &[u8], pos: &mut usize, k: usize) -> u32 {
    let p = *pos;
    *pos = p + k + 1;
    match k {
        0 => u32::from(data[p]),
        1 => u32::from(u16::from_le_bytes([data[p], data[p + 1]])),
        2 => u32::from(data[p]) | (u32::from(data[p + 1]) << 8) | (u32::from(data[p + 2]) << 16),
        _ => u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]),
    }
}

fn decode_svb_u32(data: &[u8], i: &mut usize, count: usize) -> Result<Vec<u32>, &'static str> {
    let ctrl_len = count.div_ceil(4);
    let ctrl_end = i.checked_add(ctrl_len).ok_or("svb ctrl")?;
    if ctrl_end > data.len() {
        return Err("svb ctrl");
    }
    let ctrl = &data[*i..ctrl_end];

    let full_groups = count / 4;
    let rem = count & 3;
    let mut total_bytes = 0usize;

    for &c in &ctrl[..full_groups] {
        total_bytes = total_bytes
            .checked_add(usize::from(SVB_LEN_LUT[c as usize]))
            .ok_or("svb len")?;
    }
    if rem != 0 {
        let c = ctrl[full_groups];
        let used_mask = (1u8 << (rem * 2)) - 1;
        if (c & !used_mask) != 0 {
            return Err("svb ctrl pad");
        }
        for s in 0..rem {
            let code = (c >> (s * 2)) & 3;
            total_bytes = total_bytes
                .checked_add(usize::from(code) + 1)
                .ok_or("svb len")?;
        }
    }

    let data_end = ctrl_end.checked_add(total_bytes).ok_or("svb eof")?;
    if data_end > data.len() {
        return Err("svb eof");
    }

    let mut out = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut pos = ctrl_end;

    for &c in &ctrl[..full_groups] {
        let k0 = usize::from(c & 3);
        let k1 = usize::from((c >> 2) & 3);
        let k2 = usize::from((c >> 4) & 3);
        let k3 = usize::from((c >> 6) & 3);
        if pos + 19 <= data_end {
            let w0 = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) & U32_MASKS[k0];
            pos += k0 + 1;
            let w1 = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) & U32_MASKS[k1];
            pos += k1 + 1;
            let w2 = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) & U32_MASKS[k2];
            pos += k2 + 1;
            let w3 = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) & U32_MASKS[k3];
            pos += k3 + 1;
            out.extend_from_slice(&[w0, w1, w2, w3]);
        } else {
            let w0 = read_svb_u32_scalar(data, &mut pos, k0);
            let w1 = read_svb_u32_scalar(data, &mut pos, k1);
            let w2 = read_svb_u32_scalar(data, &mut pos, k2);
            let w3 = read_svb_u32_scalar(data, &mut pos, k3);
            out.extend_from_slice(&[w0, w1, w2, w3]);
        }
    }

    if rem != 0 {
        let c = ctrl[full_groups];
        for s in 0..rem {
            let k = usize::from((c >> (s * 2)) & 3);
            out.push(read_svb_u32_scalar(data, &mut pos, k));
        }
    }

    debug_assert_eq!(pos, data_end);
    *i = data_end;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Byte-Lane Recoil rANS
// ---------------------------------------------------------------------------

fn write_lane(out: &mut Vec<u8>, lane: &[u8], recoil: RecoilConfig) {
    let comp = encode_rans_recoil(lane, recoil);
    if comp.len() < lane.len() {
        out.push(1);
        write_u32_le(out, comp.len() as u32);
        out.extend_from_slice(&comp);
    } else {
        out.push(0);
        write_u32_le(out, lane.len() as u32);
        out.extend_from_slice(lane);
    }
}

fn read_lane<'a>(
    data: &'a [u8],
    i: &mut usize,
    count: usize,
) -> Result<LaneBuf<'a>, &'static str> {
    let codec = read_u8(data, i)?;
    let len = read_u32_le(data, i)? as usize;
    let end = i.checked_add(len).ok_or("lane eof")?;
    if end > data.len() {
        return Err("lane eof");
    }
    let slice = &data[*i..end];
    *i = end;
    match codec {
        0 => {
            if slice.len() != count {
                return Err("lane raw len");
            }
            Ok(LaneBuf::Raw(slice))
        }
        1 => Ok(LaneBuf::Owned(decode_rans_recoil(slice, count)?)),
        _ => Err("lane codec"),
    }
}

fn encode_lane_rans4_u16(vals: &[u16], recoil: RecoilConfig) -> Vec<u8> {
    let mut max_v = 0u16;
    for &v in vals {
        max_v |= v;
    }
    let nlanes: u8 = if max_v <= 0xFF { 1 } else { 2 };
    let mut out = Vec::with_capacity(2 + vals.len());
    out.push(INT_LANE_RANS4);
    out.push(nlanes);

    let mut lane: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    write_lane(&mut out, &lane, recoil);

    if nlanes == 2 {
        for (dst, &v) in lane.iter_mut().zip(vals.iter()) {
            *dst = (v >> 8) as u8;
        }
        write_lane(&mut out, &lane, recoil);
    }
    out
}

fn decode_lane_rans4_u16(
    data: &[u8],
    i: &mut usize,
    count: usize,
) -> Result<Vec<u16>, &'static str> {
    let nlanes = read_u8(data, i)?;
    match nlanes {
        1 => {
            let l0 = read_lane(data, i, count)?;
            Ok(l0.as_slice().iter().map(|&b| u16::from(b)).collect())
        }
        2 => {
            let l0 = read_lane(data, i, count)?;
            let l1 = read_lane(data, i, count)?;
            Ok(l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .map(|(&b0, &b1)| u16::from(b0) | (u16::from(b1) << 8))
                .collect())
        }
        _ => Err("lane count"),
    }
}

fn encode_lane_rans4_u32(vals: &[u32], recoil: RecoilConfig) -> Vec<u8> {
    let mut max_v = 0u32;
    for &v in vals {
        max_v |= v;
    }
    let nlanes: u8 = if max_v <= 0xFF {
        1
    } else if max_v <= 0xFFFF {
        2
    } else if max_v <= 0x00FF_FFFF {
        3
    } else {
        4
    };
    let mut out = Vec::with_capacity(2 + vals.len() * usize::from(nlanes));
    out.push(INT_LANE_RANS4);
    out.push(nlanes);

    let mut lane: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    write_lane(&mut out, &lane, recoil);
    for shift in 1..usize::from(nlanes) {
        let sh = (shift * 8) as u32;
        for (dst, &v) in lane.iter_mut().zip(vals.iter()) {
            *dst = (v >> sh) as u8;
        }
        write_lane(&mut out, &lane, recoil);
    }
    out
}

fn decode_lane_rans4_u32(
    data: &[u8],
    i: &mut usize,
    count: usize,
) -> Result<Vec<u32>, &'static str> {
    let nlanes = read_u8(data, i)?;
    match nlanes {
        1 => {
            let l0 = read_lane(data, i, count)?;
            Ok(l0.as_slice().iter().map(|&b| u32::from(b)).collect())
        }
        2 => {
            let l0 = read_lane(data, i, count)?;
            let l1 = read_lane(data, i, count)?;
            Ok(l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .map(|(&b0, &b1)| u32::from(b0) | (u32::from(b1) << 8))
                .collect())
        }
        3 => {
            let l0 = read_lane(data, i, count)?;
            let l1 = read_lane(data, i, count)?;
            let l2 = read_lane(data, i, count)?;
            Ok(l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .zip(l2.as_slice().iter())
                .map(|((&b0, &b1), &b2)| {
                    u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16)
                })
                .collect())
        }
        4 => {
            let l0 = read_lane(data, i, count)?;
            let l1 = read_lane(data, i, count)?;
            let l2 = read_lane(data, i, count)?;
            let l3 = read_lane(data, i, count)?;
            Ok(l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .zip(l2.as_slice().iter())
                .zip(l3.as_slice().iter())
                .map(|(((&b0, &b1), &b2), &b3)| u32::from_le_bytes([b0, b1, b2, b3]))
                .collect())
        }
        _ => Err("lane count"),
    }
}

// ---------------------------------------------------------------------------
// Public unified stream entry points
// ---------------------------------------------------------------------------

#[inline]
fn prefer_bp128(bp_len: usize, other_len: usize) -> bool {
    (bp_len as u64) * 100 <= (other_len as u64) * 102
}

/// Encode a `u16` stream into `out` using the provided Recoil configuration
/// (0 bytes emitted when `vals` is empty).
pub fn encode_u16s_with_recoil(vals: &[u16], out: &mut Vec<u8>, recoil: RecoilConfig) {
    if vals.is_empty() {
        return;
    }
    let bp = encode_bp128_u16(vals);
    if vals.len() < 64 {
        let svb = encode_svb_u16(vals);
        if prefer_bp128(bp.len(), svb.len()) {
            out.extend_from_slice(&bp);
        } else {
            out.extend_from_slice(&svb);
        }
    } else {
        let lr = encode_lane_rans4_u16(vals, recoil);
        if prefer_bp128(bp.len(), lr.len()) {
            out.extend_from_slice(&bp);
        } else {
            out.extend_from_slice(&lr);
        }
    }
}

/// Encode a `u16` stream into `out` (0 bytes emitted when `vals` is empty).
pub fn encode_u16s(vals: &[u16], out: &mut Vec<u8>) {
    encode_u16s_with_recoil(vals, out, RecoilConfig::auto());
}

/// Decode a `u16` stream starting at `data[*i]`, returning raw byte lanes
/// without merging when encoded with `INT_LANE_RANS4`.
pub(crate) fn decode_u16s_raw_at<'a>(
    data: &'a [u8],
    i: &mut usize,
    count: usize,
) -> Result<DecodedU16s<'a>, &'static str> {
    if count > MAX_ELEMS {
        return Err("int count");
    }
    if count == 0 {
        return Ok(DecodedU16s::Vec(Vec::new()));
    }
    let tag = read_u8(data, i)?;
    match tag {
        INT_BP128 => Ok(DecodedU16s::Vec(decode_bp128_u16(data, i, count)?)),
        INT_STREAM_VBYTE => Ok(DecodedU16s::Vec(decode_svb_u16(data, i, count)?)),
        INT_LANE_RANS4 => {
            let nlanes = read_u8(data, i)?;
            match nlanes {
                1 => Ok(DecodedU16s::Lane1(read_lane(data, i, count)?)),
                2 => {
                    let l0 = read_lane(data, i, count)?;
                    let l1 = read_lane(data, i, count)?;
                    Ok(DecodedU16s::Lane2(l0, l1))
                }
                _ => Err("lane count"),
            }
        }
        _ => Err("int codec"),
    }
}

/// Decode a `u16` stream starting at `data[*i]`, advancing `*i` to the exact end of the stream.
pub fn decode_u16s_at(
    data: &[u8],
    i: &mut usize,
    count: usize,
) -> Result<Vec<u16>, &'static str> {
    if count > MAX_ELEMS {
        return Err("int count");
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let tag = read_u8(data, i)?;
    match tag {
        INT_BP128 => decode_bp128_u16(data, i, count),
        INT_STREAM_VBYTE => decode_svb_u16(data, i, count),
        INT_LANE_RANS4 => decode_lane_rans4_u16(data, i, count),
        _ => Err("int codec"),
    }
}

/// Decode one complete `u16` stream from `data`, rejecting any trailing bytes.
pub fn decode_u16s(data: &[u8], count: usize) -> Result<Vec<u16>, &'static str> {
    let mut i = 0usize;
    let out = decode_u16s_at(data, &mut i, count)?;
    if i != data.len() {
        return Err("int trailing");
    }
    Ok(out)
}

/// Encode a `u32` stream into `out` using the provided Recoil configuration
/// (0 bytes emitted when `vals` is empty).
pub fn encode_u32s_with_recoil(vals: &[u32], out: &mut Vec<u8>, recoil: RecoilConfig) {
    if vals.is_empty() {
        return;
    }
    let bp = encode_bp128_u32(vals);
    let svb = encode_svb_u32(vals);
    if vals.len() < 64 {
        if prefer_bp128(bp.len(), svb.len()) {
            out.extend_from_slice(&bp);
        } else {
            out.extend_from_slice(&svb);
        }
    } else {
        let lr = encode_lane_rans4_u32(vals, recoil);
        let best_other = if svb.len() <= lr.len() { &svb } else { &lr };
        if prefer_bp128(bp.len(), best_other.len()) {
            out.extend_from_slice(&bp);
        } else {
            out.extend_from_slice(best_other);
        }
    }
}

/// Encode a `u32` stream into `out` (0 bytes emitted when `vals` is empty).
pub fn encode_u32s(vals: &[u32], out: &mut Vec<u8>) {
    encode_u32s_with_recoil(vals, out, RecoilConfig::auto());
}

/// Decode a `u32` stream starting at `data[*i]`, advancing `*i` to the exact end of the stream.
pub fn decode_u32s_at(
    data: &[u8],
    i: &mut usize,
    count: usize,
) -> Result<Vec<u32>, &'static str> {
    if count > MAX_ELEMS {
        return Err("int count");
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let tag = read_u8(data, i)?;
    match tag {
        INT_BP128 => decode_bp128_u32(data, i, count),
        INT_STREAM_VBYTE => decode_svb_u32(data, i, count),
        INT_LANE_RANS4 => decode_lane_rans4_u32(data, i, count),
        _ => Err("int codec"),
    }
}

/// Decode one complete `u32` stream from `data`, rejecting any trailing bytes.
pub fn decode_u32s(data: &[u8], count: usize) -> Result<Vec<u32>, &'static str> {
    let mut i = 0usize;
    let out = decode_u32s_at(data, &mut i, count)?;
    if i != data.len() {
        return Err("int trailing");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn zigzag_roundtrip_extremes() {
        for v in [0, 1, -1, 2, -2, 127, -128, 32767, -32768, i32::MAX, i32::MIN] {
            let z = zigzag_i32(v);
            assert_eq!(unzigzag_u32(z), v);
        }
    }

    #[test]
    fn le_helpers_roundtrip_and_eof() {
        let mut buf = Vec::new();
        write_u16_le(&mut buf, 0x1234);
        write_u32_le(&mut buf, 0x89AB_CDEF);
        write_u64_le(&mut buf, 0x0123_4567_89AB_CDEF);
        let mut i = 0;
        assert_eq!(read_u16_le(&buf, &mut i).unwrap(), 0x1234);
        assert_eq!(read_u32_le(&buf, &mut i).unwrap(), 0x89AB_CDEF);
        assert_eq!(read_u64_le(&buf, &mut i).unwrap(), 0x0123_4567_89AB_CDEF);
        assert_eq!(i, buf.len());
        assert!(read_u16_le(&buf, &mut i).is_err());
    }

    #[test]
    fn bp128_outliers_and_all_widths() {
        // One huge outlier in block 1 must not blow up block 0 or block 2.
        let mut vals = vec![3u32; 300];
        vals[150] = u32::MAX;
        let enc = encode_bp128_u32(&vals);
        assert_eq!(decode_u32s(&enc, vals.len()).unwrap(), vals);
        // Block 0 (2b = 32B) + block 1 (32b = 512B) + block 2 (2b = 11B) + 4B header < 600B
        assert!(enc.len() < 600);

        // Test every bit width 0..=16 for u16 and 0..=32 for u32 on partial block length (131).
        for b in 0..=16u32 {
            let max_v = if b == 0 { 0 } else { ((1u32 << b) - 1) as u16 };
            let v: Vec<u16> = (0..131).map(|k| if k == 7 { max_v } else { max_v & (k as u16) }).collect();
            let e = encode_bp128_u16(&v);
            assert_eq!(decode_u16s(&e, v.len()).unwrap(), v, "u16 width {b}");
        }
        for b in 0..=32u32 {
            let max_v = if b == 0 {
                0
            } else if b == 32 {
                u32::MAX
            } else {
                (1u32 << b) - 1
            };
            let v: Vec<u32> = (0..131).map(|k| if k == 7 { max_v } else { max_v & (k as u32) }).collect();
            let e = encode_bp128_u32(&v);
            assert_eq!(decode_u32s(&e, v.len()).unwrap(), v, "u32 width {b}");
        }
    }

    #[test]
    fn stream_vbyte_all_byte_lengths_and_tails() {
        for n in [1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 257] {
            let v16: Vec<u16> = (0..n)
                .map(|k| if k.is_multiple_of(3) { (k * 317) as u16 } else { (k & 0x7F) as u16 })
                .collect();
            let e16 = encode_svb_u16(&v16);
            assert_eq!(decode_u16s(&e16, n).unwrap(), v16, "svb u16 n={n}");

            let v32: Vec<u32> = (0..n)
                .map(|k| match k & 3 {
                    0 => (k & 0xFF) as u32,
                    1 => 0x1200 + (k as u32),
                    2 => 0x0034_5600 + (k as u32),
                    _ => 0x89AB_CD00u32.wrapping_add(k as u32),
                })
                .collect();
            let e32 = encode_svb_u32(&v32);
            assert_eq!(decode_u32s(&e32, n).unwrap(), v32, "svb u32 n={n}");
        }
    }

    #[test]
    fn lane_rans4_all_lane_counts() {
        let cfg = RecoilConfig::auto();
        // 1 lane & 2 lanes for u16
        let u16_1: Vec<u16> = (0..512).map(|k| ((k * 7) & 0x3F) as u16).collect();
        let e1 = encode_lane_rans4_u16(&u16_1, cfg);
        assert_eq!(e1[1], 1);
        assert_eq!(decode_u16s(&e1, u16_1.len()).unwrap(), u16_1);

        let u16_2: Vec<u16> = (0usize..512)
            .map(|k| if k.is_multiple_of(20) { 0x0100 + (k as u16) } else { (k & 0x1F) as u16 })
            .collect();
        let e2 = encode_lane_rans4_u16(&u16_2, cfg);
        assert_eq!(e2[1], 2);
        assert_eq!(decode_u16s(&e2, u16_2.len()).unwrap(), u16_2);

        // 1..=4 lanes for u32
        for shift in [0u32, 8, 16, 24] {
            let v: Vec<u32> = (0..300)
                .map(|k| ((k as u32 & 0x1F) << shift) | (k as u32 & 7))
                .collect();
            let e = encode_lane_rans4_u32(&v, cfg);
            assert_eq!(decode_u32s(&e, v.len()).unwrap(), v, "shift={shift}");
        }
    }

    #[test]
    fn unified_empty_multi_stream_and_error_checks() {
        let mut buf = Vec::new();
        encode_u16s(&[], &mut buf);
        assert!(buf.is_empty());
        assert_eq!(decode_u16s(&buf, 0).unwrap(), Vec::<u16>::new());
        assert!(decode_u16s(&[0], 0).is_err());

        // Sequential streams decoded with *_at.
        let a: Vec<u16> = (0..200).map(|k| (k % 11) as u16).collect();
        let b: Vec<u32> = (0..150).map(|k| (k as u32) * 1000).collect();
        encode_u16s(&a, &mut buf);
        encode_u32s(&b, &mut buf);
        let mut pos = 0;
        assert_eq!(decode_u16s_at(&buf, &mut pos, a.len()).unwrap(), a);
        assert_eq!(decode_u32s_at(&buf, &mut pos, b.len()).unwrap(), b);
        assert_eq!(pos, buf.len());

        // Trailing bytes rejected by decode_u16s / decode_u32s.
        let mut one = Vec::new();
        encode_u32s(&b, &mut one);
        one.push(0xFF);
        assert!(decode_u32s(&one, b.len()).is_err());

        // MAX_ELEMS rejected.
        assert!(decode_u16s(&[0], MAX_ELEMS + 1).is_err());
        assert!(decode_u32s(&[0], MAX_ELEMS + 1).is_err());
    }
}
