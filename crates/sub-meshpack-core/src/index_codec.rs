//! Exact-order index codec (`IDX_FIFO_HWM`, `IDX_DELTA`) and deterministic
//! triangle-walk spatial prediction plan (`PredPlan`).
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::int_codec::{
    decode_u32s, decode_u32s_at, encode_u32s, read_u32_le, unzigzag_u32, write_u32_le, zigzag_i32,
    MAX_ELEMS,
};
use crate::rans::{decode_rans4, encode_rans4};
use alloc::vec;
use alloc::vec::Vec;

pub const IDX_EMPTY: u8 = 0;
pub const IDX_FIFO_HWM: u8 = 1;
pub const IDX_DELTA: u8 = 2;

const COMP_U8: u32 = 5121;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const DRAW_TRIANGLES: u32 = 4;

const PREALLOC_CAP: usize = 1 << 18;

/// Single deterministic vertex prediction operation produced by [`build_pred_plan`].
///
/// - `kind == 0`: copy previous vertex (`last`, or `0` for the first vertex)
/// - `kind == 1`: copy neighbor `a`
/// - `kind == 2`: midpoint `(a + b) >> 1`
/// - `kind == 3`: parallelogram `a + b - c`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredOp {
    pub dst: u32,
    pub kind: u8,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

/// Deterministic causal prediction order over all `0..vertex_count` vertices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredPlan {
    pub ops: Vec<PredOp>,
}

#[inline]
fn comp_elem_size(comp_type: u32) -> Result<usize, &'static str> {
    match comp_type {
        COMP_U8 => Ok(1),
        COMP_U16 => Ok(2),
        COMP_U32 => Ok(4),
        _ => Err("idx comp_type"),
    }
}

#[inline]
fn comp_max_val(comp_type: u32) -> Result<u32, &'static str> {
    match comp_type {
        COMP_U8 => Ok(u32::from(u8::MAX)),
        COMP_U16 => Ok(u32::from(u16::MAX)),
        COMP_U32 => Ok(u32::MAX),
        _ => Err("idx comp_type"),
    }
}

#[inline]
fn push_raw_index(raw: &mut Vec<u8>, comp_type: u32, v: u32) {
    match comp_type {
        COMP_U8 => raw.push(v as u8),
        COMP_U16 => raw.extend_from_slice(&(v as u16).to_le_bytes()),
        _ => raw.extend_from_slice(&v.to_le_bytes()),
    }
}

fn parse_raw_indices(raw: &[u8], comp_type: u32) -> Result<Vec<u32>, &'static str> {
    let elem = comp_elem_size(comp_type)?;
    if !raw.len().is_multiple_of(elem) {
        return Err("idx bytes");
    }
    let count = raw.len() / elem;
    if count > MAX_ELEMS || count > u32::MAX as usize {
        return Err("idx count");
    }
    let mut out = Vec::with_capacity(count);
    match comp_type {
        COMP_U8 => out.extend(raw.iter().map(|&b| u32::from(b))),
        COMP_U16 => {
            for c in raw.chunks_exact(2) {
                out.push(u32::from(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        COMP_U32 => {
            for c in raw.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        _ => return Err("idx comp_type"),
    }
    Ok(out)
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
fn find_in_vert_fifo(vert_fifo: &[u32; 16], vhead: usize, x: u32) -> Option<u8> {
    let filled = vhead.min(16);
    for s in 0..filled {
        if vert_fifo[(vhead - 1 - s) & 15] == x {
            return Some(s as u8);
        }
    }
    None
}

fn encode_fifo_hwm(indices: &[u32]) -> Vec<u8> {
    let ntris = indices.len() / 3;
    let mut edge_fifo = [(0u32, 0u32); 16];
    let mut ehead = 0usize;
    let mut vert_fifo = [0u32; 16];
    let mut vhead = 0usize;
    let mut next_v = 0u32;
    let mut last_v = 0u32;

    let mut cmds = Vec::with_capacity(ntris);
    let mut aux_nibbles: Vec<u8> = Vec::new();
    let mut miss_u32s: Vec<u32> = Vec::new();

    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);

        let efilled = ehead.min(16);
        let mut hit = None;
        for e in 0..efilled {
            let edge = edge_fifo[(ehead - 1 - e) & 15];
            if edge == (b, a) {
                hit = Some((e, 0usize, a, b, c));
                break;
            }
            if edge == (c, b) {
                hit = Some((e, 1usize, b, c, a));
                break;
            }
            if edge == (a, c) {
                hit = Some((e, 2usize, c, a, b));
                break;
            }
        }

        if let Some((e, rot, v0, v1, v2)) = hit {
            let v2_kind = if v2 == next_v {
                0usize
            } else if let Some(slot) = find_in_vert_fifo(&vert_fifo, vhead, v2) {
                aux_nibbles.push(slot);
                1usize
            } else {
                let zz_v0 = zigzag_i32(v2.wrapping_sub(v0) as i32);
                let zz_v1 = zigzag_i32(v2.wrapping_sub(v1) as i32);
                if zz_v0 <= zz_v1 {
                    miss_u32s.push(zz_v0);
                    2usize
                } else {
                    miss_u32s.push(zz_v1);
                    3usize
                }
            };
            cmds.push(((e * 3 + rot) * 4 + v2_kind) as u8);
            next_v = next_v.max(v2.wrapping_add(1));
            last_v = v2;
            vert_fifo[vhead & 15] = v2;
            vhead += 1;
            edge_fifo[ehead & 15] = (v1, v2);
            ehead += 1;
            edge_fifo[ehead & 15] = (v2, v0);
            ehead += 1;
        } else {
            let mut ks = [0u8; 3];
            for (slot_k, &x) in ks.iter_mut().zip([a, b, c].iter()) {
                let k = if x == next_v {
                    0u8
                } else if let Some(slot) = find_in_vert_fifo(&vert_fifo, vhead, x) {
                    aux_nibbles.push(slot);
                    1u8
                } else {
                    let zz_next = zigzag_i32(x.wrapping_sub(next_v) as i32);
                    let zz_last = zigzag_i32(x.wrapping_sub(last_v) as i32);
                    if zz_next <= zz_last {
                        miss_u32s.push(zz_next);
                        2u8
                    } else {
                        miss_u32s.push(zz_last);
                        3u8
                    }
                };
                *slot_k = k;
                next_v = next_v.max(x.wrapping_add(1));
                last_v = x;
                vert_fifo[vhead & 15] = x;
                vhead += 1;
            }
            edge_fifo[ehead & 15] = (a, b);
            ehead += 1;
            edge_fifo[ehead & 15] = (b, c);
            ehead += 1;
            edge_fifo[ehead & 15] = (c, a);
            ehead += 1;
            cmds.push(192 + (ks[0] << 4) + (ks[1] << 2) + ks[2]);
        }
    }

    let mut payload = Vec::with_capacity(ntris + aux_nibbles.len() / 2 + miss_u32s.len() * 2 + 16);

    // Commands stream: raw (0) or rans4 (1).
    let cmd_comp = encode_rans4(&cmds);
    if cmd_comp.len() < cmds.len() {
        payload.push(1);
        write_u32_le(&mut payload, cmd_comp.len() as u32);
        payload.extend_from_slice(&cmd_comp);
    } else {
        payload.push(0);
        write_u32_le(&mut payload, cmds.len() as u32);
        payload.extend_from_slice(&cmds);
    }

    // Aux nibbles: nibble-packed (low nibble first), with optional rans4 when aux_count >= 128.
    let aux_count = aux_nibbles.len();
    write_u32_le(&mut payload, aux_count as u32);
    if aux_count > 0 {
        let packed_len = aux_count.div_ceil(2);
        let mut aux_packed = vec![0u8; packed_len];
        for (idx, &nib) in aux_nibbles.iter().enumerate() {
            if (idx & 1) == 0 {
                aux_packed[idx >> 1] = nib & 0x0F;
            } else {
                aux_packed[idx >> 1] |= (nib & 0x0F) << 4;
            }
        }
        if aux_count >= 128 {
            let aux_comp = encode_rans4(&aux_packed);
            if aux_comp.len() < aux_packed.len() {
                payload.push(1);
                write_u32_le(&mut payload, aux_comp.len() as u32);
                payload.extend_from_slice(&aux_comp);
            } else {
                payload.push(0);
                write_u32_le(&mut payload, aux_packed.len() as u32);
                payload.extend_from_slice(&aux_packed);
            }
        } else {
            payload.push(0);
            write_u32_le(&mut payload, aux_packed.len() as u32);
            payload.extend_from_slice(&aux_packed);
        }
    }

    // Miss deltas via unified integer stream codec.
    write_u32_le(&mut payload, miss_u32s.len() as u32);
    encode_u32s(&miss_u32s, &mut payload);
    payload
}

fn decode_fifo_hwm(
    payload: &[u8],
    comp_type: u32,
    count: usize,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let elem_size = comp_elem_size(comp_type)?;
    let max_val = comp_max_val(comp_type)?;
    if count == 0 || !count.is_multiple_of(3) {
        return Err("idx fifo count");
    }
    let raw_bytes_len = count.checked_mul(elem_size).ok_or("idx overflow")?;
    let ntris = count / 3;

    let mut pos = 0usize;
    let cmd_codec = read_u8(payload, &mut pos)?;
    let cmd_len = read_u32_le(payload, &mut pos)? as usize;
    let cmd_end = pos.checked_add(cmd_len).ok_or("idx cmd eof")?;
    if cmd_end > payload.len() {
        return Err("idx cmd eof");
    }
    let cmd_slice = &payload[pos..cmd_end];
    pos = cmd_end;
    let cmd_owned: Vec<u8>;
    let cmds: &[u8] = match cmd_codec {
        0 => {
            if cmd_slice.len() != ntris {
                return Err("idx cmd len");
            }
            cmd_slice
        }
        1 => {
            cmd_owned = decode_rans4(cmd_slice, ntris)?;
            &cmd_owned
        }
        _ => return Err("idx cmd codec"),
    };

    let aux_count = read_u32_le(payload, &mut pos)? as usize;
    if aux_count > count {
        return Err("idx aux count");
    }
    let aux_owned: Vec<u8>;
    let aux_packed: &[u8] = if aux_count > 0 {
        let aux_packed_len = aux_count.div_ceil(2);
        let aux_codec = read_u8(payload, &mut pos)?;
        let aux_len = read_u32_le(payload, &mut pos)? as usize;
        let aux_end = pos.checked_add(aux_len).ok_or("idx aux eof")?;
        if aux_end > payload.len() {
            return Err("idx aux eof");
        }
        let aux_slice = &payload[pos..aux_end];
        pos = aux_end;
        match aux_codec {
            0 => {
                if aux_slice.len() != aux_packed_len {
                    return Err("idx aux len");
                }
                aux_slice
            }
            1 => {
                aux_owned = decode_rans4(aux_slice, aux_packed_len)?;
                &aux_owned
            }
            _ => return Err("idx aux codec"),
        }
    } else {
        &[]
    };
    if (aux_count & 1) == 1 && (aux_packed[aux_packed.len() - 1] >> 4) != 0 {
        return Err("idx aux pad");
    }

    let miss_count = read_u32_le(payload, &mut pos)? as usize;
    if miss_count > count {
        return Err("idx miss count");
    }
    let miss_u32s = decode_u32s_at(payload, &mut pos, miss_count)?;
    if pos != payload.len() {
        return Err("idx trailing");
    }

    let mut edge_fifo = [(0u32, 0u32); 16];
    let mut ehead = 0usize;
    let mut vert_fifo = [0u32; 16];
    let mut vhead = 0usize;
    let mut next_v = 0u32;
    let mut last_v = 0u32;
    let mut aux_idx = 0usize;
    let mut miss_idx = 0usize;

    let mut indices = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut raw = Vec::with_capacity(raw_bytes_len.min(1 << 20));

    let read_aux = |aux_idx: &mut usize| -> Result<usize, &'static str> {
        let idx = *aux_idx;
        if idx >= aux_count {
            return Err("idx aux eof");
        }
        *aux_idx = idx + 1;
        let b = aux_packed[idx >> 1];
        let nib = if (idx & 1) == 0 { b & 0x0F } else { b >> 4 };
        Ok(usize::from(nib))
    };

    for &cmd in cmds {
        let (a, b, c) = if cmd < 192 {
            let v2_kind = cmd & 3;
            let t = cmd >> 2;
            let rot = t % 3;
            let e = usize::from(t / 3);
            if e >= ehead.min(16) {
                return Err("idx edge fifo");
            }
            let (v1, v0) = edge_fifo[(ehead - 1 - e) & 15];
            let v2 = match v2_kind {
                0 => next_v,
                1 => {
                    let s = read_aux(&mut aux_idx)?;
                    if s >= vhead.min(16) {
                        return Err("idx vert fifo");
                    }
                    vert_fifo[(vhead - 1 - s) & 15]
                }
                2 => {
                    if miss_idx >= miss_count {
                        return Err("idx miss eof");
                    }
                    let zz = miss_u32s[miss_idx];
                    miss_idx += 1;
                    v0.wrapping_add(unzigzag_u32(zz) as u32)
                }
                _ => {
                    if miss_idx >= miss_count {
                        return Err("idx miss eof");
                    }
                    let zz = miss_u32s[miss_idx];
                    miss_idx += 1;
                    v1.wrapping_add(unzigzag_u32(zz) as u32)
                }
            };
            next_v = next_v.max(v2.wrapping_add(1));
            last_v = v2;
            vert_fifo[vhead & 15] = v2;
            vhead += 1;
            edge_fifo[ehead & 15] = (v1, v2);
            ehead += 1;
            edge_fifo[ehead & 15] = (v2, v0);
            ehead += 1;
            match rot {
                0 => (v0, v1, v2),
                1 => (v2, v0, v1),
                _ => (v1, v2, v0),
            }
        } else {
            let bits = cmd - 192;
            let ks = [(bits >> 4) & 3, (bits >> 2) & 3, bits & 3];
            let mut tri = [0u32; 3];
            for (dst, k) in tri.iter_mut().zip(ks) {
                let x = match k {
                    0 => next_v,
                    1 => {
                        let s = read_aux(&mut aux_idx)?;
                        if s >= vhead.min(16) {
                            return Err("idx vert fifo");
                        }
                        vert_fifo[(vhead - 1 - s) & 15]
                    }
                    2 => {
                        if miss_idx >= miss_count {
                            return Err("idx miss eof");
                        }
                        let zz = miss_u32s[miss_idx];
                        miss_idx += 1;
                        next_v.wrapping_add(unzigzag_u32(zz) as u32)
                    }
                    _ => {
                        if miss_idx >= miss_count {
                            return Err("idx miss eof");
                        }
                        let zz = miss_u32s[miss_idx];
                        miss_idx += 1;
                        last_v.wrapping_add(unzigzag_u32(zz) as u32)
                    }
                };
                *dst = x;
                next_v = next_v.max(x.wrapping_add(1));
                last_v = x;
                vert_fifo[vhead & 15] = x;
                vhead += 1;
            }
            let [a, b, c] = tri;
            edge_fifo[ehead & 15] = (a, b);
            ehead += 1;
            edge_fifo[ehead & 15] = (b, c);
            ehead += 1;
            edge_fifo[ehead & 15] = (c, a);
            ehead += 1;
            (a, b, c)
        };

        if a > max_val || b > max_val || c > max_val {
            return Err("idx range");
        }
        indices.push(a);
        indices.push(b);
        indices.push(c);
        push_raw_index(&mut raw, comp_type, a);
        push_raw_index(&mut raw, comp_type, b);
        push_raw_index(&mut raw, comp_type, c);
    }

    if aux_idx != aux_count || miss_idx != miss_count {
        return Err("idx unused");
    }

    Ok((raw, indices))
}

fn encode_delta(indices: &[u32]) -> Vec<u8> {
    let mut deltas = Vec::with_capacity(indices.len());
    let mut prev = 0u32;
    for &idx in indices {
        deltas.push(zigzag_i32(idx.wrapping_sub(prev) as i32));
        prev = idx;
    }
    let mut payload = Vec::new();
    encode_u32s(&deltas, &mut payload);
    payload
}

fn decode_delta(
    payload: &[u8],
    comp_type: u32,
    count: usize,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let elem_size = comp_elem_size(comp_type)?;
    let max_val = comp_max_val(comp_type)?;
    let raw_bytes_len = count.checked_mul(elem_size).ok_or("idx overflow")?;
    let deltas = decode_u32s(payload, count)?;
    let mut indices = Vec::with_capacity(count.min(PREALLOC_CAP));
    let mut raw = Vec::with_capacity(raw_bytes_len.min(1 << 20));
    let mut prev = 0u32;
    for d in deltas {
        prev = prev.wrapping_add(unzigzag_u32(d) as u32);
        if prev > max_val {
            return Err("idx range");
        }
        indices.push(prev);
        push_raw_index(&mut raw, comp_type, prev);
    }
    Ok((raw, indices))
}

/// Encode raw glTF index bytes (`u8`/`u16`/`u32` or non-indexed `comp_type == 0`),
/// preserving exact index values and exact order.
pub fn encode_indices(
    raw: &[u8],
    comp_type: u32,
    draw_mode: u32,
) -> Result<(u8, Vec<u8>), &'static str> {
    if comp_type == 0 {
        if !raw.is_empty() {
            return Err("idx non-empty");
        }
        return Ok((IDX_EMPTY, Vec::new()));
    }
    let indices = parse_raw_indices(raw, comp_type)?;
    if draw_mode == DRAW_TRIANGLES && !indices.is_empty() && indices.len().is_multiple_of(3) {
        Ok((IDX_FIFO_HWM, encode_fifo_hwm(&indices)))
    } else {
        Ok((IDX_DELTA, encode_delta(&indices)))
    }
}

/// Decode an encoded index payload back into both raw glTF bytes and `Vec<u32>`.
pub fn decode_indices(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let count_usize = count as usize;
    if count_usize > MAX_ELEMS {
        return Err("idx count");
    }
    match codec {
        IDX_EMPTY => {
            if comp_type != 0 || count != 0 || !payload.is_empty() {
                return Err("idx empty");
            }
            Ok((Vec::new(), Vec::new()))
        }
        IDX_FIFO_HWM => decode_fifo_hwm(payload, comp_type, count_usize),
        IDX_DELTA => decode_delta(payload, comp_type, count_usize),
        _ => Err("idx codec"),
    }
}

#[inline(always)]
fn edge_hash(lo: u32, hi: u32) -> usize {
    (lo.wrapping_mul(0x9E37_79B1) ^ hi.wrapping_mul(0x85EB_CA6B)) as usize & 4095
}

#[inline(always)]
fn insert_edge(cache: &mut [(u32, u32, u32)], p: u32, q: u32, opp: u32) {
    if p != q && opp != p && opp != q {
        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
        cache[edge_hash(lo, hi)] = (lo, hi, opp);
    }
}

/// Build a deterministic $O(T + V)$ spatial prediction plan over indexed triangles (`mode == 4`).
///
/// Returns `None` if `vertex_count == 0`, `indices` is empty or not a multiple of 3,
/// `vertex_count > MAX_ELEMS`, or any index is `>= vertex_count`.
pub fn build_pred_plan(indices: &[u32], vertex_count: u32) -> Option<PredPlan> {
    let v_count = vertex_count as usize;
    if v_count == 0 || v_count > MAX_ELEMS || indices.is_empty() || !indices.len().is_multiple_of(3)
    {
        return None;
    }
    for &idx in indices {
        if idx >= vertex_count {
            return None;
        }
    }

    let mut seen = vec![false; v_count];
    let mut ops = Vec::with_capacity(v_count);
    let mut edge_cache = vec![(u32::MAX, u32::MAX, u32::MAX); 4096];

    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        for (u, v, w) in [(a, b, c), (b, c, a), (c, a, b)] {
            if !seen[w as usize] {
                let su = seen[u as usize];
                let sv = seen[v as usize];
                let op = if su && sv {
                    let mut para = None;
                    if u != v {
                        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                        let (clo, chi, copp) = edge_cache[edge_hash(lo, hi)];
                        if clo == lo && chi == hi && copp < vertex_count && seen[copp as usize] {
                            para = Some(copp);
                        }
                    }
                    if let Some(opp) = para {
                        PredOp {
                            dst: w,
                            kind: 3,
                            a: u,
                            b: v,
                            c: opp,
                        }
                    } else {
                        PredOp {
                            dst: w,
                            kind: 2,
                            a: u,
                            b: v,
                            c: 0,
                        }
                    }
                } else if su {
                    PredOp {
                        dst: w,
                        kind: 1,
                        a: u,
                        b: 0,
                        c: 0,
                    }
                } else if sv {
                    PredOp {
                        dst: w,
                        kind: 1,
                        a: v,
                        b: 0,
                        c: 0,
                    }
                } else {
                    PredOp {
                        dst: w,
                        kind: 0,
                        a: 0,
                        b: 0,
                        c: 0,
                    }
                };
                seen[w as usize] = true;
                ops.push(op);
            }
        }
        insert_edge(&mut edge_cache, a, b, c);
        insert_edge(&mut edge_cache, b, c, a);
        insert_edge(&mut edge_cache, c, a, b);
    }

    for (v, &was_seen) in seen.iter().enumerate() {
        if !was_seen {
            ops.push(PredOp {
                dst: v as u32,
                kind: 0,
                a: 0,
                b: 0,
                c: 0,
            });
        }
    }

    Some(PredPlan { ops })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_u16(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pack_u32(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn empty_and_typed_indices_roundtrip() {
        // Non-indexed
        let (c, p) = encode_indices(&[], 0, 4).unwrap();
        assert_eq!(c, IDX_EMPTY);
        assert!(p.is_empty());
        let (r, idx) = decode_indices(c, &p, 0, 0).unwrap();
        assert!(r.is_empty() && idx.is_empty());
        assert!(decode_indices(IDX_EMPTY, &[0], 0, 0).is_err());
        assert!(decode_indices(IDX_EMPTY, &[], COMP_U16, 0).is_err());

        // u8 indices (triangles -> FIFO_HWM)
        let u8_raw = vec![0u8, 1, 2, 2, 1, 3, 3, 1, 4, 4, 2, 0];
        let (c, p) = encode_indices(&u8_raw, COMP_U8, 4).unwrap();
        assert_eq!(c, IDX_FIFO_HWM);
        let (r, idx) = decode_indices(c, &p, COMP_U8, u8_raw.len() as u32).unwrap();
        assert_eq!(r, u8_raw);
        assert_eq!(idx, vec![0, 1, 2, 2, 1, 3, 3, 1, 4, 4, 2, 0]);

        // u16 indices on non-triangle draw mode (LINES = 1 -> IDX_DELTA)
        let lines = vec![0u16, 1, 1, 2, 2, 1000, 1000, 500];
        let raw16 = pack_u16(&lines);
        let (c, p) = encode_indices(&raw16, COMP_U16, 1).unwrap();
        assert_eq!(c, IDX_DELTA);
        let (r, idx) = decode_indices(c, &p, COMP_U16, lines.len() as u32).unwrap();
        assert_eq!(r, raw16);
        assert_eq!(idx, lines.iter().map(|&v| u32::from(v)).collect::<Vec<_>>());

        // u32 indices with large jumps & misses (> u16::MAX)
        let big = vec![
            0u32, 1, 2, 2, 1, 3, 100_000, 100_001, 100_002, 100_002, 100_001, 50,
            100_000, 100_002, 200_000,
        ];
        let raw32 = pack_u32(&big);
        let (c, p) = encode_indices(&raw32, COMP_U32, 4).unwrap();
        assert_eq!(c, IDX_FIFO_HWM);
        let (r, idx) = decode_indices(c, &p, COMP_U32, big.len() as u32).unwrap();
        assert_eq!(r, raw32);
        assert_eq!(idx, big);

        // Decoding u32 values > 65535 as u16 must fail range check.
        assert!(decode_indices(c, &p, COMP_U16, big.len() as u32).is_err());
    }

    #[test]
    fn fifo_grid_hits_misses_and_all_rotations() {
        // 16x16 regular quad grid (512 tris) exercises edge hits, vert FIFO hits,
        // high-water-mark misses, and rans4 compression on commands & aux nibbles.
        let w = 16u32;
        let h = 16u32;
        let mut tris = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i0 = y * (w + 1) + x;
                let i1 = i0 + 1;
                let i2 = i0 + (w + 1);
                let i3 = i2 + 1;
                // Vary triangle rotation so rot 0, 1, 2 are all exercised.
                match (x + y) % 3 {
                    0 => {
                        tris.extend_from_slice(&[i0, i1, i2]);
                        tris.extend_from_slice(&[i2, i1, i3]);
                    }
                    1 => {
                        tris.extend_from_slice(&[i1, i2, i0]);
                        tris.extend_from_slice(&[i1, i3, i2]);
                    }
                    _ => {
                        tris.extend_from_slice(&[i2, i0, i1]);
                        tris.extend_from_slice(&[i3, i2, i1]);
                    }
                }
            }
        }
        let raw = pack_u32(&tris);
        let (c, p) = encode_indices(&raw, COMP_U32, 4).unwrap();
        assert_eq!(c, IDX_FIFO_HWM);
        // Should compress well below 1 byte/index.
        assert!(p.len() < tris.len());
        let (dec_raw, dec_idx) = decode_indices(c, &p, COMP_U32, tris.len() as u32).unwrap();
        assert_eq!(dec_raw, raw);
        assert_eq!(dec_idx, tris);

        // Trailing byte must fail.
        let mut bad = p.clone();
        bad.push(0);
        assert!(decode_indices(c, &bad, COMP_U32, tris.len() as u32).is_err());
    }

    #[test]
    fn fifo_non_hwm_two_rail_strip_v0_delta() {
        // Non-HWM 2-rail triangle strip: rail A = 1000..1500 (step +1), rail B = 0..1000 (step +2).
        // `next_v` immediately jumps to 1002 on tri 0, so edge-hit misses benefit strongly from
        // coding `v2 - v0` (+1 / +2) rather than `v2 - next_v` (-1000).
        let mut tris = Vec::with_capacity(500 * 6);
        for k in 0u32..500 {
            let a0 = 1000 + k;
            let a1 = 1001 + k;
            let b0 = k * 2;
            let b1 = (k + 1) * 2;
            tris.extend_from_slice(&[a1, a0, b0]);
            tris.extend_from_slice(&[b0, b1, a1]);
        }
        let raw = pack_u32(&tris);
        let (c, p) = encode_indices(&raw, COMP_U32, 4).unwrap();
        assert_eq!(c, IDX_FIFO_HWM);
        // 1000 tris (3000 u32 indices = 12,000 B raw); v0-relative miss coding keeps payload < 800 B.
        assert!(p.len() < 800, "unexpectedly large 2-rail strip: {} B", p.len());
        let (dec_raw, dec_idx) = decode_indices(c, &p, COMP_U32, tris.len() as u32).unwrap();
        assert_eq!(dec_raw, raw);
        assert_eq!(dec_idx, tris);
    }

    #[test]
    fn pred_plan_covers_all_kinds_and_causality() {
        // Two shared-edge triangles (0,1,2) + (2,1,3) + disconnected vertex 4 + separate tri (5,6,7)
        let indices = vec![0u32, 1, 2, 2, 1, 3, 5, 6, 7];
        let plan = build_pred_plan(&indices, 8).unwrap();
        assert_eq!(plan.ops.len(), 8);

        let mut seen = [false; 8];
        let mut kinds = [0u32; 4];
        for op in &plan.ops {
            let d = op.dst as usize;
            assert!(!seen[d], "vertex {d} emitted twice");
            match op.kind {
                0 => {}
                1 => assert!(seen[op.a as usize]),
                2 => {
                    assert!(seen[op.a as usize]);
                    assert!(seen[op.b as usize]);
                }
                3 => {
                    assert!(seen[op.a as usize]);
                    assert!(seen[op.b as usize]);
                    assert!(seen[op.c as usize]);
                }
                _ => panic!("invalid kind"),
            }
            kinds[op.kind as usize] += 1;
            seen[d] = true;
        }
        assert!(seen.iter().all(|&s| s));
        // Must have observed all 4 prediction kinds: unvisited/seed(0), neighbor(1), midpoint(2), parallelogram(3).
        assert!(kinds[0] >= 2); // seed + unvisited vertex 4
        assert!(kinds[1] >= 1);
        assert!(kinds[2] >= 1);
        assert_eq!(kinds[3], 1); // vertex 3 predicted from (2, 1) opposite 0

        // Out-of-bounds index must return None.
        assert!(build_pred_plan(&[0, 1, 8], 8).is_none());
        assert!(build_pred_plan(&[0, 1], 8).is_none());
        assert!(build_pred_plan(&[], 8).is_none());
        assert!(build_pred_plan(&[0, 1, 2], 0).is_none());
    }
}
