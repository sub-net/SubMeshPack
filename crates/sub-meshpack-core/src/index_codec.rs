//! Index codecs (`IDX_FIFO_HWM`, `IDX_DELTA`, `IDX_MESHLET_STRIP`) and
//! deterministic triangle-walk spatial prediction plan (`PredPlan`).
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::int_codec::{
    decode_u32s_at_with_par, decode_u32s_with_par, encode_u32s_with_recoil, read_u32_le,
    unzigzag_u32, write_u32_le, zigzag_i32, MAX_ELEMS,
};
use crate::rans::{
    decode_rans_recoil, decode_rans_recoil_serial, encode_rans_recoil, RecoilConfig,
};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

pub const IDX_EMPTY: u8 = 0;
pub const IDX_FIFO_HWM: u8 = 1;
pub const IDX_DELTA: u8 = 2;
pub const IDX_MESHLET_STRIP: u8 = 3;

/// Maximum unique vertices per meshlet (matches mesh-shader / WebGPU workgroup bounds).
pub const MAX_MESHLET_VERTS: usize = 64;
/// Maximum triangles per meshlet (matches mesh-shader / WebGPU workgroup bounds).
pub const MAX_MESHLET_TRIS: usize = 126;

const COMP_U8: u32 = 5121;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const DRAW_TRIANGLES: u32 = 4;

const BRANCH_SLOTS: usize = 8;
const CMD_RESTART: u8 = 14;

/// Index codec selection policy for triangle primitives (`mode == 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IndexMode {
    /// Automatically choose the smallest encoded stream among `IDX_FIFO_HWM`,
    /// `IDX_DELTA`, and `IDX_MESHLET_STRIP`.
    #[default]
    Auto,
    /// Force `IDX_MESHLET_STRIP` for triangle buffers (falls back to `IDX_DELTA`
    /// on non-triangle draw modes or non-multiple-of-3 index buffers).
    Meshlets,
    /// Preserve exact input triangle order (`IDX_FIFO_HWM` for triangles,
    /// `IDX_DELTA` otherwise).
    FifoOnly,
}

const PRED_DST_MASK: u32 = 0x3FFF_FFFF;

/// Single deterministic vertex prediction operation produced by [`build_pred_plan`].
///
/// Packed to 16 bytes (4 ops per 64-byte cache line): `kind` occupies the top 2 bits
/// of `dst_and_kind`, and `dst` occupies the low 30 bits (`MAX_ELEMS < 2^30`).
///
/// - `kind == 0`: copy previous vertex (`last`, or `0` for the first vertex)
/// - `kind == 1`: copy neighbor `a`
/// - `kind == 2`: midpoint `(a + b) >> 1`
/// - `kind == 3`: parallelogram `a + b - c`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredOp {
    dst_and_kind: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

impl PredOp {
    #[inline(always)]
    pub const fn new(dst: u32, kind: u8, a: u32, b: u32, c: u32) -> Self {
        debug_assert!(dst <= PRED_DST_MASK);
        debug_assert!(kind <= 3);
        Self {
            dst_and_kind: (dst & PRED_DST_MASK) | ((kind as u32) << 30),
            a,
            b,
            c,
        }
    }

    #[inline(always)]
    pub const fn dst(self) -> u32 {
        self.dst_and_kind & PRED_DST_MASK
    }

    #[inline(always)]
    pub const fn kind(self) -> u8 {
        (self.dst_and_kind >> 30) as u8
    }

    #[inline(always)]
    pub const fn has_neighbor(self) -> bool {
        self.dst_and_kind >= (1u32 << 30)
    }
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

trait RawIndexFmt {
    const ELEM_SIZE: usize;
    const TRI_BYTES: usize;

    fn write_one(dst: &mut [u8], v: u32);
    fn write_tri(dst: &mut [u8], a: u32, b: u32, c: u32);
}

struct FmtU8;
impl RawIndexFmt for FmtU8 {
    const ELEM_SIZE: usize = 1;
    const TRI_BYTES: usize = 3;

    #[inline(always)]
    fn write_one(dst: &mut [u8], v: u32) {
        dst[0] = v as u8;
    }

    #[inline(always)]
    fn write_tri(dst: &mut [u8], a: u32, b: u32, c: u32) {
        dst.copy_from_slice(&[a as u8, b as u8, c as u8]);
    }
}

struct FmtU16;
impl RawIndexFmt for FmtU16 {
    const ELEM_SIZE: usize = 2;
    const TRI_BYTES: usize = 6;

    #[inline(always)]
    fn write_one(dst: &mut [u8], v: u32) {
        dst.copy_from_slice(&(v as u16).to_le_bytes());
    }

    #[inline(always)]
    fn write_tri(dst: &mut [u8], a: u32, b: u32, c: u32) {
        let [a0, a1] = (a as u16).to_le_bytes();
        let [b0, b1] = (b as u16).to_le_bytes();
        let [c0, c1] = (c as u16).to_le_bytes();
        dst.copy_from_slice(&[a0, a1, b0, b1, c0, c1]);
    }
}

struct FmtU32;
impl RawIndexFmt for FmtU32 {
    const ELEM_SIZE: usize = 4;
    const TRI_BYTES: usize = 12;

    #[inline(always)]
    fn write_one(dst: &mut [u8], v: u32) {
        dst.copy_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn write_tri(dst: &mut [u8], a: u32, b: u32, c: u32) {
        let a_b = a.to_le_bytes();
        let b_b = b.to_le_bytes();
        let c_b = c.to_le_bytes();
        dst.copy_from_slice(&[
            a_b[0], a_b[1], a_b[2], a_b[3], b_b[0], b_b[1], b_b[2], b_b[3], c_b[0], c_b[1], c_b[2],
            c_b[3],
        ]);
    }
}

#[inline]
fn resolve_max_val(
    comp_max: u32,
    vertex_bound: Option<u32>,
    count: usize,
) -> Result<u32, &'static str> {
    match vertex_bound {
        None => Ok(comp_max),
        Some(0) => {
            if count > 0 {
                Err("idx range")
            } else {
                Ok(comp_max)
            }
        }
        Some(vc) => Ok(comp_max.min(vc - 1)),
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
        COMP_U16 => out.extend(
            raw.chunks_exact(2)
                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))),
        ),
        COMP_U32 => out.extend(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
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

fn write_rans_or_raw(bytes: &[u8], recoil: RecoilConfig, out: &mut Vec<u8>) {
    let comp = encode_rans_recoil(bytes, recoil);
    if comp.len() < bytes.len() {
        out.push(1);
        write_u32_le(out, comp.len() as u32);
        out.extend_from_slice(&comp);
    } else {
        out.push(0);
        write_u32_le(out, bytes.len() as u32);
        out.extend_from_slice(bytes);
    }
}

enum ByteStream<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl ByteStream<'_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            ByteStream::Borrowed(s) => s,
            ByteStream::Owned(v) => v.as_slice(),
        }
    }
}

fn read_rans_or_raw<'a>(
    payload: &'a [u8],
    pos: &mut usize,
    expected_len: usize,
    allow_par: bool,
) -> Result<ByteStream<'a>, &'static str> {
    let codec = read_u8(payload, pos)?;
    let enc_len = read_u32_le(payload, pos)? as usize;
    let end = pos.checked_add(enc_len).ok_or("idx stream eof")?;
    if end > payload.len() {
        return Err("idx stream eof");
    }
    let slice = &payload[*pos..end];
    *pos = end;
    match codec {
        0 => {
            if slice.len() != expected_len {
                return Err("idx stream len");
            }
            Ok(ByteStream::Borrowed(slice))
        }
        1 => {
            let dec = if allow_par {
                decode_rans_recoil(slice, expected_len)?
            } else {
                decode_rans_recoil_serial(slice, expected_len)?
            };
            Ok(ByteStream::Owned(dec))
        }
        _ => Err("idx stream codec"),
    }
}

// ---------------------------------------------------------------------------
// IDX_FIFO_HWM (exact-order 16-entry edge/vertex FIFO + high-watermark)
// ---------------------------------------------------------------------------

/// Precomputed `(edge_slot, rot, v2_kind)` table for `IDX_FIFO_HWM` hit commands `0..192`,
/// eliminating per-triangle `t / 3` and `t % 3` division/modulo during decode.
const FIFO_CMD_LUT: [(u8, u8, u8); 192] = {
    let mut lut = [(0u8, 0u8, 0u8); 192];
    let mut cmd = 0usize;
    while cmd < 192 {
        let v2_kind = (cmd & 3) as u8;
        let t = cmd >> 2;
        let rot = (t % 3) as u8;
        let e = (t / 3) as u8;
        lut[cmd] = (e, rot, v2_kind);
        cmd += 1;
    }
    lut
};

#[inline(always)]
fn pack_edge_u64(u: u32, v: u32) -> u64 {
    ((u as u64) << 32) | (v as u64)
}

#[inline(always)]
fn find_in_vert_fifo(vert_fifo: &[u32; 16], vhead: usize, x: u32) -> Option<u8> {
    if vhead >= 16 {
        let top = vhead & 15;
        for (s, &v) in vert_fifo[..top].iter().rev().enumerate() {
            if v == x {
                return Some(s as u8);
            }
        }
        for (s, &v) in vert_fifo[top..].iter().rev().enumerate() {
            if v == x {
                return Some((top + s) as u8);
            }
        }
    } else {
        for (s, &v) in vert_fifo[..vhead].iter().rev().enumerate() {
            if v == x {
                return Some(s as u8);
            }
        }
    }
    None
}

#[inline(always)]
fn find_in_edge_fifo(
    edge_fifo: &[u64; 16],
    ehead: usize,
    e_ba: u64,
    e_cb: u64,
    e_ac: u64,
) -> Option<(usize, u8)> {
    #[inline(always)]
    fn match_rot(edge: u64, e_ba: u64, e_cb: u64, e_ac: u64) -> Option<u8> {
        if (edge == e_ba) | (edge == e_cb) | (edge == e_ac) {
            Some(if edge == e_ba {
                0
            } else if edge == e_cb {
                1
            } else {
                2
            })
        } else {
            None
        }
    }

    if ehead >= 16 {
        let top = ehead & 15;
        for (e, &edge) in edge_fifo[..top].iter().rev().enumerate() {
            if let Some(rot) = match_rot(edge, e_ba, e_cb, e_ac) {
                return Some((e, rot));
            }
        }
        for (e, &edge) in edge_fifo[top..].iter().rev().enumerate() {
            if let Some(rot) = match_rot(edge, e_ba, e_cb, e_ac) {
                return Some((top + e, rot));
            }
        }
    } else {
        for (e, &edge) in edge_fifo[..ehead].iter().rev().enumerate() {
            if let Some(rot) = match_rot(edge, e_ba, e_cb, e_ac) {
                return Some((e, rot));
            }
        }
    }
    None
}

fn encode_fifo_hwm(indices: &[u32], recoil: RecoilConfig) -> Vec<u8> {
    let ntris = indices.len() / 3;
    let mut edge_fifo = [0u64; 16];
    let mut ehead = 0usize;
    let mut vert_fifo = [0u32; 16];
    let mut vhead = 0usize;
    let mut next_v = 0u32;
    let mut last_v = 0u32;

    let mut cmds = Vec::with_capacity(ntris);
    let mut aux_packed: Vec<u8> = Vec::new();
    let mut aux_count = 0usize;
    let mut miss_u32s: Vec<u32> = Vec::new();

    let mut push_aux = |slot: u8| {
        if (aux_count & 1) == 0 {
            aux_packed.push(slot & 0x0F);
        } else {
            let last = aux_packed.len() - 1;
            aux_packed[last] |= (slot & 0x0F) << 4;
        }
        aux_count += 1;
    };

    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let e_ba = pack_edge_u64(b, a);
        let e_cb = pack_edge_u64(c, b);
        let e_ac = pack_edge_u64(a, c);

        if let Some((e, rot)) = find_in_edge_fifo(&edge_fifo, ehead, e_ba, e_cb, e_ac) {
            let (v0, v1, v2) = match rot {
                0 => (a, b, c),
                1 => (b, c, a),
                _ => (c, a, b),
            };
            let v2_kind = if v2 == next_v {
                0usize
            } else if let Some(slot) = find_in_vert_fifo(&vert_fifo, vhead, v2) {
                push_aux(slot);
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
            cmds.push(((e * 3 + usize::from(rot)) * 4 + v2_kind) as u8);
            next_v = next_v.max(v2.wrapping_add(1));
            last_v = v2;
            vert_fifo[vhead & 15] = v2;
            vhead += 1;
            edge_fifo[ehead & 15] = pack_edge_u64(v1, v2);
            edge_fifo[(ehead + 1) & 15] = pack_edge_u64(v2, v0);
            ehead += 2;
        } else {
            let mut ks = [0u8; 3];
            for (slot_k, &x) in ks.iter_mut().zip([a, b, c].iter()) {
                let k = if x == next_v {
                    0u8
                } else if let Some(slot) = find_in_vert_fifo(&vert_fifo, vhead, x) {
                    push_aux(slot);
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
            edge_fifo[ehead & 15] = pack_edge_u64(a, b);
            edge_fifo[(ehead + 1) & 15] = pack_edge_u64(b, c);
            edge_fifo[(ehead + 2) & 15] = pack_edge_u64(c, a);
            ehead += 3;
            cmds.push(192 + (ks[0] << 4) + (ks[1] << 2) + ks[2]);
        }
    }

    let mut payload = Vec::with_capacity(ntris + aux_packed.len() + miss_u32s.len() * 2 + 16);

    // Commands stream: raw (0) or Recoil rANS (1).
    write_rans_or_raw(&cmds, recoil, &mut payload);

    // Aux nibbles: nibble-packed (low nibble first), with optional rANS when aux_count >= 128.
    write_u32_le(&mut payload, aux_count as u32);
    if aux_count > 0 {
        if aux_count >= 128 {
            write_rans_or_raw(&aux_packed, recoil, &mut payload);
        } else {
            payload.push(0);
            write_u32_le(&mut payload, aux_packed.len() as u32);
            payload.extend_from_slice(&aux_packed);
        }
    }

    // Miss deltas via unified integer stream codec.
    write_u32_le(&mut payload, miss_u32s.len() as u32);
    encode_u32s_with_recoil(&miss_u32s, &mut payload, recoil);
    payload
}

fn try_vec_zeroed<T: Copy>(len: usize, zero: T) -> Result<Vec<T>, &'static str> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| "oom")?;
    v.resize(len, zero);
    Ok(v)
}

#[cold]
#[inline(never)]
fn cold_err<T>(msg: &'static str) -> Result<T, &'static str> {
    Err(msg)
}

fn decode_fifo_hwm_loop<F: RawIndexFmt, const NEED_U32: bool>(
    cmds: &[u8],
    aux_packed: &[u8],
    aux_count: usize,
    miss_u32s: &[u32],
    max_val: u32,
    count: usize,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let miss_count = miss_u32s.len();
    // Caller guarantees `aux_packed.len() == aux_count.div_ceil(2)`, so clamping
    // lets LLVM elide bounds checks on `aux_packed[idx >> 1]` while preserving `aux_count`.
    let aux_count = aux_count.min(aux_packed.len().saturating_mul(2));
    // Fast-path ceiling for `cmd == 192` (3 fresh sequential vertices `next_v..=next_v+2`)
    // that guarantees `c <= max_val` and `c + 1 <= u32::MAX` without wrapping.
    let fresh_tri_limit = max_val.min(u32::MAX - 1).checked_sub(2);
    let mut edge_fifo = [(0u32, 0u32); 16];
    let mut ehead = 0usize;
    let mut vert_fifo = [0u32; 16];
    let mut vhead = 0usize;
    let mut next_v = 0u32;
    let mut last_v = 0u32;
    let mut aux_idx = 0usize;
    let mut miss_idx = 0usize;

    let raw_len = count.checked_mul(F::ELEM_SIZE).ok_or("idx overflow")?;
    let mut raw = try_vec_zeroed(raw_len, 0u8)?;
    let mut indices = if NEED_U32 {
        try_vec_zeroed(count, 0u32)?
    } else {
        Vec::new()
    };
    let mut idx_iter = indices.chunks_exact_mut(3);

    for (&cmd, rdst) in cmds.iter().zip(raw.chunks_exact_mut(F::TRI_BYTES)) {
        let (a, b, c) = if cmd < 192 {
            let (e_u8, rot, v2_kind) = FIFO_CMD_LUT[usize::from(cmd)];
            let e = usize::from(e_u8);
            // `e < 16`, so `e >= ehead` is exact for `e >= ehead.min(16)`.
            if e >= ehead {
                return cold_err("idx edge fifo");
            }
            let (v1, v0) = edge_fifo[ehead.wrapping_sub(1).wrapping_sub(e) & 15];
            let v2 = match v2_kind {
                0 => next_v,
                1 => {
                    if aux_idx >= aux_count {
                        return cold_err("idx aux eof");
                    }
                    let b = aux_packed[aux_idx >> 1];
                    let s = usize::from((b >> ((aux_idx & 1) << 2)) & 0x0F);
                    aux_idx += 1;
                    // `s < 16`, so `s >= vhead` is exact for `s >= vhead.min(16)`.
                    if s >= vhead {
                        return cold_err("idx vert fifo");
                    }
                    vert_fifo[vhead.wrapping_sub(1).wrapping_sub(s) & 15]
                }
                _ => {
                    if miss_idx >= miss_count {
                        return cold_err("idx miss eof");
                    }
                    let zz = miss_u32s[miss_idx];
                    miss_idx += 1;
                    let base = if v2_kind == 2 { v0 } else { v1 };
                    base.wrapping_add(unzigzag_u32(zz) as u32)
                }
            };
            // `v0` and `v1` were already range-checked when pushed to `edge_fifo`.
            if v2 > max_val {
                return cold_err("idx range");
            }
            next_v = next_v.max(v2.wrapping_add(1));
            last_v = v2;
            vert_fifo[vhead & 15] = v2;
            vhead += 1;
            edge_fifo[ehead & 15] = (v1, v2);
            edge_fifo[(ehead + 1) & 15] = (v2, v0);
            ehead += 2;
            match rot {
                0 => (v0, v1, v2),
                1 => (v2, v0, v1),
                _ => (v1, v2, v0),
            }
        } else if cmd == 192 && matches!(fresh_tri_limit, Some(lim) if next_v <= lim) {
            let a = next_v;
            let b = a + 1;
            let c = a + 2;
            next_v = c + 1;
            last_v = c;
            vert_fifo[vhead & 15] = a;
            vert_fifo[(vhead + 1) & 15] = b;
            vert_fifo[(vhead + 2) & 15] = c;
            vhead += 3;
            edge_fifo[ehead & 15] = (a, b);
            edge_fifo[(ehead + 1) & 15] = (b, c);
            edge_fifo[(ehead + 2) & 15] = (c, a);
            ehead += 3;
            (a, b, c)
        } else {
            let bits = cmd - 192;
            let ks = [bits >> 4, (bits >> 2) & 3, bits & 3];
            let mut tri = [0u32; 3];
            for (dst, k) in tri.iter_mut().zip(ks) {
                let x = match k {
                    0 => next_v,
                    1 => {
                        if aux_idx >= aux_count {
                            return cold_err("idx aux eof");
                        }
                        let b = aux_packed[aux_idx >> 1];
                        let s = usize::from((b >> ((aux_idx & 1) << 2)) & 0x0F);
                        aux_idx += 1;
                        if s >= vhead {
                            return cold_err("idx vert fifo");
                        }
                        vert_fifo[vhead.wrapping_sub(1).wrapping_sub(s) & 15]
                    }
                    _ => {
                        if miss_idx >= miss_count {
                            return cold_err("idx miss eof");
                        }
                        let zz = miss_u32s[miss_idx];
                        miss_idx += 1;
                        let base = if k == 2 { next_v } else { last_v };
                        base.wrapping_add(unzigzag_u32(zz) as u32)
                    }
                };
                *dst = x;
                next_v = next_v.max(x.wrapping_add(1));
                last_v = x;
                vert_fifo[vhead & 15] = x;
                vhead += 1;
            }
            let [a, b, c] = tri;
            if a.max(b).max(c) > max_val {
                return cold_err("idx range");
            }
            edge_fifo[ehead & 15] = (a, b);
            edge_fifo[(ehead + 1) & 15] = (b, c);
            edge_fifo[(ehead + 2) & 15] = (c, a);
            ehead += 3;
            (a, b, c)
        };

        F::write_tri(rdst, a, b, c);
        if NEED_U32 {
            if let Some(idst) = idx_iter.next() {
                idst[0] = a;
                idst[1] = b;
                idst[2] = c;
            }
        }
    }

    if aux_idx != aux_count || miss_idx != miss_count {
        return cold_err("idx unused");
    }

    Ok((raw, indices))
}

fn prepare_fifo_hwm<'a>(
    payload: &'a [u8],
    comp_type: u32,
    count: usize,
    allow_par: bool,
) -> Result<PreparedIndicesKind<'a>, &'static str> {
    let elem_size = comp_elem_size(comp_type)?;
    let _comp_max = comp_max_val(comp_type)?;
    if count == 0 || !count.is_multiple_of(3) {
        return Err("idx fifo count");
    }
    let _raw_bytes_len = count.checked_mul(elem_size).ok_or("idx overflow")?;
    let ntris = count / 3;

    let mut pos = 0usize;
    let cmds = read_rans_or_raw(payload, &mut pos, ntris, allow_par)?;

    let aux_count = read_u32_le(payload, &mut pos)? as usize;
    if aux_count > count {
        return Err("idx aux count");
    }
    let aux_packed = if aux_count > 0 {
        let aux_packed_len = aux_count.div_ceil(2);
        read_rans_or_raw(payload, &mut pos, aux_packed_len, allow_par)?
    } else {
        ByteStream::Borrowed(&[])
    };
    let aux_slice = aux_packed.as_slice();
    if (aux_count & 1) == 1 && (aux_slice[aux_slice.len() - 1] >> 4) != 0 {
        return Err("idx aux pad");
    }

    let miss_count = read_u32_le(payload, &mut pos)? as usize;
    if miss_count > count {
        return Err("idx miss count");
    }
    let miss_u32s = decode_u32s_at_with_par(payload, &mut pos, miss_count, allow_par)?;
    if pos != payload.len() {
        return Err("idx trailing");
    }

    Ok(PreparedIndicesKind::FifoHwm {
        cmds,
        aux_packed,
        aux_count,
        miss_u32s,
    })
}

// ---------------------------------------------------------------------------
// IDX_DELTA (exact-order ZigZag delta + unified integer codec)
// ---------------------------------------------------------------------------

fn encode_delta(indices: &[u32], recoil: RecoilConfig) -> Vec<u8> {
    let mut deltas = Vec::with_capacity(indices.len());
    let mut prev = 0u32;
    for &idx in indices {
        deltas.push(zigzag_i32(idx.wrapping_sub(prev) as i32));
        prev = idx;
    }
    let mut payload = Vec::new();
    encode_u32s_with_recoil(&deltas, &mut payload, recoil);
    payload
}

fn decode_delta_loop<F: RawIndexFmt, const NEED_U32: bool>(
    deltas: &mut [u32],
    max_val: u32,
) -> Result<Vec<u8>, &'static str> {
    let raw_len = deltas
        .len()
        .checked_mul(F::ELEM_SIZE)
        .ok_or("idx overflow")?;
    let mut raw = try_vec_zeroed(raw_len, 0u8)?;
    let mut prev = 0u32;
    let mut max_seen = 0u32;
    for (slot, rdst) in deltas.iter_mut().zip(raw.chunks_exact_mut(F::ELEM_SIZE)) {
        prev = prev.wrapping_add(unzigzag_u32(*slot) as u32);
        max_seen = max_seen.max(prev);
        if NEED_U32 {
            *slot = prev;
        }
        F::write_one(rdst, prev);
    }
    if max_seen > max_val {
        return Err("idx range");
    }
    Ok(raw)
}

fn prepare_delta<'a>(
    payload: &'a [u8],
    comp_type: u32,
    count: usize,
    allow_par: bool,
) -> Result<PreparedIndicesKind<'a>, &'static str> {
    let elem_size = comp_elem_size(comp_type)?;
    let _comp_max = comp_max_val(comp_type)?;
    let _raw_bytes_len = count.checked_mul(elem_size).ok_or("idx overflow")?;
    let deltas = decode_u32s_with_par(payload, count, allow_par)?;
    Ok(PreparedIndicesKind::Delta { deltas })
}

// ---------------------------------------------------------------------------
// IDX_MESHLET_STRIP (<= 64 verts, <= 126 tris generalized triangle strips)
// ---------------------------------------------------------------------------

/// Local directed half-edge table for one meshlet (`<= 64` verts, `<= 126` tris).
/// Key is `((u as usize) << 6) | (v as usize)` in `0..4096`.
struct MeshletEdgeMap {
    head: Vec<u16>,
    gen: Vec<u16>,
    cur_gen: u16,
    next: [u16; MAX_MESHLET_TRIS * 3],
    tri: [u8; MAX_MESHLET_TRIS * 3],
    opp: [u8; MAX_MESHLET_TRIS * 3],
    edge_count: usize,
}

impl MeshletEdgeMap {
    fn with_max_verts(max_verts: usize) -> Self {
        let cap = max_verts.clamp(1, MAX_MESHLET_VERTS) << 6;
        Self {
            head: vec![u16::MAX; cap],
            gen: vec![0u16; cap],
            cur_gen: 0,
            next: [u16::MAX; MAX_MESHLET_TRIS * 3],
            tri: [0u8; MAX_MESHLET_TRIS * 3],
            opp: [0u8; MAX_MESHLET_TRIS * 3],
            edge_count: 0,
        }
    }

    fn reset(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.gen.fill(0);
            self.cur_gen = 1;
        }
        self.edge_count = 0;
    }

    #[inline]
    fn insert(&mut self, u: u8, v: u8, opp: u8, ti: u8) {
        let key = ((u as usize) << 6) | (v as usize);
        let idx = self.edge_count;
        self.edge_count = idx + 1;
        let prev = if self.gen[key] == self.cur_gen {
            self.head[key]
        } else {
            self.gen[key] = self.cur_gen;
            u16::MAX
        };
        self.next[idx] = prev;
        self.tri[idx] = ti;
        self.opp[idx] = opp;
        self.head[key] = idx as u16;
    }

    #[inline]
    fn has_unemitted(&self, u: u8, v: u8, used: &[bool; MAX_MESHLET_TRIS]) -> bool {
        let key = ((u as usize) << 6) | (v as usize);
        if self.gen[key] != self.cur_gen {
            return false;
        }
        let mut idx = self.head[key];
        while idx != u16::MAX {
            if !used[self.tri[idx as usize] as usize] {
                return true;
            }
            idx = self.next[idx as usize];
        }
        false
    }

    #[inline]
    fn find_best(
        &self,
        e0: u8,
        e1: u8,
        pred_v: u8,
        used: &[bool; MAX_MESHLET_TRIS],
        tri_nbrs: &[u8; MAX_MESHLET_TRIS],
    ) -> Option<(usize, u8, bool)> {
        let key = ((e0 as usize) << 6) | (e1 as usize);
        if self.gen[key] != self.cur_gen {
            return None;
        }
        let p1 = (pred_v + 1) & 63;
        let m1 = pred_v.wrapping_sub(1) & 63;
        let mut best: Option<(usize, u8, bool, u8)> = None;
        let mut idx = self.head[key];
        while idx != u16::MAX {
            let ti = self.tri[idx as usize] as usize;
            if !used[ti] {
                let v = self.opp[idx as usize];
                let pm1 = v == p1 || v == m1;
                let deg = tri_nbrs[ti];
                let better = match best {
                    None => true,
                    Some((_, _, b_pm1, b_deg)) => (pm1 && !b_pm1) || (pm1 == b_pm1 && deg < b_deg),
                };
                if better {
                    best = Some((ti, v, pm1, deg));
                }
            }
            idx = self.next[idx as usize];
        }
        best.map(|(ti, v, pm1, _)| (ti, v, pm1))
    }
}

/// Compact arbitrary global `u32` vertex IDs into dense ascending IDs `0..U`,
/// returning `(dense_to_global, dense_tris)`.
fn compact_vertex_ids(indices: &[u32]) -> (Vec<u32>, Vec<[u32; 3]>) {
    let ntris = indices.len() / 3;
    let mut max_v = 0u32;
    for &v in indices {
        if v > max_v {
            max_v = v;
        }
    }

    let dense_limit = indices
        .len()
        .saturating_mul(2)
        .saturating_add(1024)
        .min(MAX_ELEMS);

    if (max_v as usize) < dense_limit {
        let mut g2d = vec![u32::MAX; (max_v as usize) + 1];
        for &v in indices {
            g2d[v as usize] = 1;
        }
        let mut d2g = Vec::with_capacity(indices.len().min((max_v as usize) + 1));
        for (g, slot) in g2d.iter_mut().enumerate() {
            if *slot != u32::MAX {
                *slot = d2g.len() as u32;
                d2g.push(g as u32);
            }
        }
        let mut tris = Vec::with_capacity(ntris);
        for t in indices.chunks_exact(3) {
            tris.push([g2d[t[0] as usize], g2d[t[1] as usize], g2d[t[2] as usize]]);
        }
        (d2g, tris)
    } else {
        let mut d2g = indices.to_vec();
        d2g.sort_unstable();
        d2g.dedup();
        let mut tris = Vec::with_capacity(ntris);
        for t in indices.chunks_exact(3) {
            let a = d2g.binary_search(&t[0]).unwrap_or(0) as u32;
            let b = d2g.binary_search(&t[1]).unwrap_or(0) as u32;
            let c = d2g.binary_search(&t[2]).unwrap_or(0) as u32;
            tris.push([a, b, c]);
        }
        (d2g, tris)
    }
}

#[inline]
fn tri_unique_verts(t: [u32; 3]) -> ([u32; 3], usize) {
    let [a, b, c] = t;
    if a == b {
        if a == c {
            ([a, 0, 0], 1)
        } else {
            ([a, c, 0], 2)
        }
    } else if a == c || b == c {
        ([a, b, 0], 2)
    } else {
        ([a, b, c], 3)
    }
}

#[allow(clippy::too_many_arguments)]
fn push_vertex_candidates(
    v: usize,
    v_off: &[u32],
    v_tris: &[u32],
    v_cursor: &mut [u32],
    tri_emitted: &[bool],
    t_cand_gen: &mut [u32],
    cur_gen: u32,
    cand_tris: &mut Vec<u32>,
    cap: usize,
) -> bool {
    let end = v_off[v + 1] as usize;
    let mut cur = v_cursor[v] as usize;
    let mut pushed = 0usize;
    let mut added_any = false;
    while cur < end {
        let t = v_tris[cur] as usize;
        if tri_emitted[t] {
            cur += 1;
            continue;
        }
        if t_cand_gen[t] != cur_gen {
            t_cand_gen[t] = cur_gen;
            cand_tris.push(t as u32);
            pushed += 1;
            added_any = true;
            if pushed >= cap {
                cur += 1;
                break;
            }
        }
        cur += 1;
    }
    v_cursor[v] = cur as u32;
    added_any
}

#[allow(clippy::too_many_arguments)]
fn encode_one_meshlet_strips(
    m_verts_dense: &mut [u32],
    m_tris: &[u32],
    tri_dense: &[[u32; 3]],
    d2g: &[u32],
    v_local_id: &mut [u8],
    edge_map: &mut MeshletEdgeMap,
    hdr_vcounts: &mut Vec<u8>,
    hdr_tcounts: &mut Vec<u8>,
    meshlet_bases: &mut Vec<u32>,
    meshlet_gaps: &mut Vec<u32>,
    prev_base: &mut u32,
    cmds: &mut Vec<u8>,
    local_deltas: &mut Vec<u8>,
    emitted_indices: &mut Vec<u32>,
) {
    // Sort dense vertex IDs ascending -> global vertex IDs are strictly ascending.
    m_verts_dense.sort_unstable();
    let vc = m_verts_dense.len();
    let tc = m_tris.len();

    let mut m_global = [0u32; MAX_MESHLET_VERTS];
    for (k, &dv) in m_verts_dense.iter().enumerate() {
        v_local_id[dv as usize] = k as u8;
        m_global[k] = d2g[dv as usize];
    }

    hdr_vcounts.push(vc as u8);
    hdr_tcounts.push(tc as u8);

    let base = m_global[0];
    meshlet_bases.push(zigzag_i32(base.wrapping_sub(*prev_base) as i32));
    *prev_base = base;
    for k in 1..vc {
        meshlet_gaps.push(m_global[k] - m_global[k - 1] - 1);
    }

    let mut local_tris = [[0u8; 3]; MAX_MESHLET_TRIS];
    edge_map.reset();
    for (ti, &gt) in m_tris.iter().enumerate() {
        let [da, db, dc] = tri_dense[gt as usize];
        let la = v_local_id[da as usize];
        let lb = v_local_id[db as usize];
        let lc = v_local_id[dc as usize];
        local_tris[ti] = [la, lb, lc];
        let ti_u8 = ti as u8;
        edge_map.insert(la, lb, lc, ti_u8);
        edge_map.insert(lb, lc, la, ti_u8);
        edge_map.insert(lc, la, lb, ti_u8);
    }

    let mut used = [false; MAX_MESHLET_TRIS];
    let mut tri_nbrs = [0u8; MAX_MESHLET_TRIS];
    for ti in 0..tc {
        let [a, b, c] = local_tris[ti];
        let mut n = 0u8;
        if edge_map.has_unemitted(b, a, &used) {
            n += 1;
        }
        if edge_map.has_unemitted(c, b, &used) {
            n += 1;
        }
        if edge_map.has_unemitted(a, c, &used) {
            n += 1;
        }
        tri_nbrs[ti] = n;
    }

    let mut branch_edges = [(0u8, 0u8); BRANCH_SLOTS];
    let mut bhead = 0usize;
    let mut has_prev = false;
    let mut p0 = 0u8;
    let mut p1 = 0u8;
    let mut p2 = 0u8;
    let mut last_side = false; // false = Right, true = Left
    let mut done = 0usize;

    while done < tc {
        if has_prev {
            let flip_side = !last_side;
            let (fe0, fe1, fpred) = if flip_side {
                (p0, p2, p0)
            } else {
                (p2, p1, p1)
            };
            let (se0, se1, spred) = if last_side {
                (p0, p2, p0)
            } else {
                (p2, p1, p1)
            };

            let c_flip = edge_map.find_best(fe0, fe1, fpred, &used, &tri_nbrs);
            let c_same = edge_map.find_best(se0, se1, spred, &used, &tri_nbrs);

            let chosen = match (c_flip, c_same) {
                (Some((fti, fv, fpm1)), Some((sti, sv, spm1))) => {
                    if !fpm1 && spm1 {
                        Some((false, last_side, se0, se1, spred, sti, sv))
                    } else {
                        Some((true, flip_side, fe0, fe1, fpred, fti, fv))
                    }
                }
                (Some((fti, fv, _)), None) => Some((true, flip_side, fe0, fe1, fpred, fti, fv)),
                (None, Some((sti, sv, _))) => Some((false, last_side, se0, se1, spred, sti, sv)),
                (None, None) => None,
            };

            if let Some((is_flip, chosen_side, e0, e1, pred, ti, v)) = chosen {
                let unused = if chosen_side { (p2, p1) } else { (p0, p2) };
                branch_edges[bhead & (BRANCH_SLOTS - 1)] = unused;
                bhead += 1;

                let cmd = if v == ((pred + 1) & 63) {
                    if is_flip {
                        0
                    } else {
                        3
                    }
                } else if v == (pred.wrapping_sub(1) & 63) {
                    if is_flip {
                        1
                    } else {
                        4
                    }
                } else {
                    local_deltas.push(v.wrapping_sub(pred) & 63);
                    if is_flip {
                        2
                    } else {
                        5
                    }
                };
                cmds.push(cmd);
                used[ti] = true;
                done += 1;
                p0 = e0;
                p1 = e1;
                p2 = v;
                last_side = chosen_side;
                emitted_indices.push(m_global[p0 as usize]);
                emitted_indices.push(m_global[p1 as usize]);
                emitted_indices.push(m_global[p2 as usize]);
                continue;
            }
        }

        // Try recent unused branch edges before issuing a full restart.
        let bfilled = bhead.min(BRANCH_SLOTS);
        let mut branch_hit = None;
        for s in 0..bfilled {
            let (e0, e1) = branch_edges[(bhead - 1 - s) & (BRANCH_SLOTS - 1)];
            if let Some((ti, v, pm1)) = edge_map.find_best(e0, e1, e0, &used, &tri_nbrs) {
                branch_hit = Some((s, e0, e1, ti, v));
                if pm1 {
                    break;
                }
            }
        }
        if let Some((s, e0, e1, ti, v)) = branch_hit {
            cmds.push((6 + s) as u8);
            local_deltas.push(v.wrapping_sub(e0) & 63);
            used[ti] = true;
            done += 1;
            p0 = e0;
            p1 = e1;
            p2 = v;
            last_side = false;
            has_prev = true;
            emitted_indices.push(m_global[p0 as usize]);
            emitted_indices.push(m_global[p1 as usize]);
            emitted_indices.push(m_global[p2 as usize]);
            continue;
        }

        // Restart: pick an unemitted triangle with lowest local neighbor count and
        // lowest min local vertex ID (corners first for clean row/patch strips).
        let mut best_ti = 0usize;
        let mut best_key = (u8::MAX, u8::MAX);
        for ti in 0..tc {
            if !used[ti] {
                let [a, b, c] = local_tris[ti];
                let min_v = a.min(b).min(c);
                let key = (tri_nbrs[ti], min_v);
                if key < best_key {
                    best_key = key;
                    best_ti = ti;
                }
            }
        }
        let [a, b, c] = local_tris[best_ti];
        let rots = [(a, b, c), (b, c, a), (c, a, b)];
        let mut best_rot = rots[0];
        let mut best_rscore = i32::MIN;
        for &(r0, r1, r2) in &rots {
            let mut score = 0i32;
            if let Some((_, _, pm1)) = edge_map.find_best(r2, r1, r1, &used, &tri_nbrs) {
                score += if pm1 { 40 } else { 20 };
            }
            if let Some((_, _, pm1)) = edge_map.find_best(r0, r2, r0, &used, &tri_nbrs) {
                score += if pm1 { 35 } else { 15 };
            }
            score -= i32::from(r0);
            if score > best_rscore {
                best_rscore = score;
                best_rot = (r0, r1, r2);
            }
        }
        let (r0, r1, r2) = best_rot;
        cmds.push(CMD_RESTART);
        local_deltas.push(r0);
        local_deltas.push(r1.wrapping_sub(r0) & 63);
        local_deltas.push(r2.wrapping_sub(r0) & 63);
        branch_edges[bhead & (BRANCH_SLOTS - 1)] = (r1, r0);
        bhead += 1;
        used[best_ti] = true;
        done += 1;
        p0 = r0;
        p1 = r1;
        p2 = r2;
        last_side = false;
        has_prev = true;
        emitted_indices.push(m_global[p0 as usize]);
        emitted_indices.push(m_global[p1 as usize]);
        emitted_indices.push(m_global[p2 as usize]);
    }
}

fn encode_meshlet_strip(indices: &[u32], recoil: RecoilConfig) -> (Vec<u8>, Vec<u32>) {
    let ntris = indices.len() / 3;
    let (d2g, tri_dense) = compact_vertex_ids(indices);
    let ucount = d2g.len();

    // Fast path: primitive already fits inside a single meshlet (<= 64 verts, <= 126 tris).
    // Skip CSR adjacency construction and greedy partitioning entirely.
    if ntris <= MAX_MESHLET_TRIS && ucount <= MAX_MESHLET_VERTS {
        let mut m_verts: Vec<u32> = (0..ucount as u32).collect();
        let m_tris: Vec<u32> = (0..ntris as u32).collect();
        let mut v_local_id = vec![0u8; ucount];
        let mut edge_map = MeshletEdgeMap::with_max_verts(ucount);
        let mut hdr_vcounts = Vec::with_capacity(1);
        let mut hdr_tcounts = Vec::with_capacity(1);
        let mut meshlet_bases = Vec::with_capacity(1);
        let mut meshlet_gaps = Vec::with_capacity(ucount.saturating_sub(1));
        let mut prev_base = 0u32;
        let mut cmds = Vec::with_capacity(ntris);
        let mut local_deltas = Vec::with_capacity(ntris / 2 + 16);
        let mut emitted_indices = Vec::with_capacity(indices.len());

        encode_one_meshlet_strips(
            &mut m_verts,
            &m_tris,
            &tri_dense,
            &d2g,
            &mut v_local_id,
            &mut edge_map,
            &mut hdr_vcounts,
            &mut hdr_tcounts,
            &mut meshlet_bases,
            &mut meshlet_gaps,
            &mut prev_base,
            &mut cmds,
            &mut local_deltas,
            &mut emitted_indices,
        );

        let hdr_bytes = [hdr_vcounts[0], hdr_tcounts[0]];
        let mut payload = Vec::with_capacity(ntris + 64);
        write_u32_le(&mut payload, 1);
        payload.push(0);
        write_u32_le(&mut payload, 2);
        payload.extend_from_slice(&hdr_bytes);
        encode_u32s_with_recoil(&meshlet_bases, &mut payload, recoil);
        encode_u32s_with_recoil(&meshlet_gaps, &mut payload, recoil);
        write_rans_or_raw(&cmds, recoil, &mut payload);
        write_u32_le(&mut payload, local_deltas.len() as u32);
        if !local_deltas.is_empty() {
            write_rans_or_raw(&local_deltas, recoil, &mut payload);
        }
        return (payload, emitted_indices);
    }

    // Build CSR vertex-to-triangle adjacency over dense vertices `0..ucount`.
    let mut deg = vec![0u32; ucount];
    let mut total_adj = 0usize;
    for &t in &tri_dense {
        let (uv, n) = tri_unique_verts(t);
        for &v in &uv[..n] {
            deg[v as usize] += 1;
        }
        total_adj += n;
    }
    let mut v_off = vec![0u32; ucount + 1];
    let mut acc = 0u32;
    for (v, &d) in deg.iter().enumerate() {
        v_off[v] = acc;
        acc += d;
    }
    v_off[ucount] = acc;

    let mut v_tris = vec![0u32; total_adj];
    let mut fill = v_off[..ucount].to_vec();
    for (ti, &t) in tri_dense.iter().enumerate() {
        let (uv, n) = tri_unique_verts(t);
        for &v in &uv[..n] {
            let p = fill[v as usize] as usize;
            v_tris[p] = ti as u32;
            fill[v as usize] = (p + 1) as u32;
        }
    }

    let mut live_deg = deg;
    fill.copy_from_slice(&v_off[..ucount]);
    let mut v_first = fill;
    let mut v_cursor = v_first.clone();
    let mut tri_emitted = vec![false; ntris];
    let mut remaining_tris = ntris;
    let mut seed_tri_cursor = 0usize;

    let mut v_in_meshlet = vec![0u32; ucount];
    let mut v_local_order = vec![0u8; ucount];
    let mut v_local_id = vec![0u8; ucount];
    let mut t_cand_gen = vec![0u32; ntris];
    let mut cur_gen = 0u32;

    let mut frontier: Vec<u32> = Vec::new();
    let mut frontier_in = vec![false; ucount];

    let mut m_verts: Vec<u32> = Vec::with_capacity(MAX_MESHLET_VERTS);
    let mut m_tris: Vec<u32> = Vec::with_capacity(MAX_MESHLET_TRIS);
    let mut cand_tris: Vec<u32> = Vec::with_capacity(256);

    let mut edge_map = MeshletEdgeMap::with_max_verts(ucount);
    let mut hdr_vcounts: Vec<u8> = Vec::new();
    let mut hdr_tcounts: Vec<u8> = Vec::new();
    let mut meshlet_bases: Vec<u32> = Vec::new();
    let mut meshlet_gaps: Vec<u32> = Vec::new();
    let mut prev_base = 0u32;
    let mut cmds: Vec<u8> = Vec::with_capacity(ntris);
    let mut local_deltas: Vec<u8> = Vec::with_capacity(ntris / 2 + 16);
    let mut emitted_indices: Vec<u32> = Vec::with_capacity(indices.len());

    let add_tri = |ti: usize,
                   m_verts: &mut Vec<u32>,
                   m_tris: &mut Vec<u32>,
                   tri_emitted: &mut [bool],
                   remaining_tris: &mut usize,
                   live_deg: &mut [u32],
                   v_in_meshlet: &mut [u32],
                   v_local_order: &mut [u8],
                   v_cursor: &mut [u32],
                   t_cand_gen: &mut [u32],
                   cur_gen: u32,
                   cand_tris: &mut Vec<u32>| {
        tri_emitted[ti] = true;
        *remaining_tris -= 1;
        m_tris.push(ti as u32);
        let (uv, n) = tri_unique_verts(tri_dense[ti]);
        for &dv in &uv[..n] {
            let vi = dv as usize;
            live_deg[vi] -= 1;
            if v_in_meshlet[vi] != cur_gen {
                v_in_meshlet[vi] = cur_gen;
                v_local_order[vi] = m_verts.len() as u8;
                m_verts.push(dv);
                let cap = if live_deg[vi] > 128 { 64 } else { usize::MAX };
                push_vertex_candidates(
                    vi,
                    &v_off,
                    &v_tris,
                    v_cursor,
                    tri_emitted,
                    t_cand_gen,
                    cur_gen,
                    cand_tris,
                    cap,
                );
            }
        }
    };

    while remaining_tris > 0 {
        cur_gen = cur_gen.wrapping_add(1);
        if cur_gen == 0 {
            v_in_meshlet.fill(0);
            t_cand_gen.fill(0);
            cur_gen = 1;
        }
        m_verts.clear();
        m_tris.clear();
        cand_tris.clear();

        // Pick a seed triangle from the live boundary frontier (lowest live_deg, then lowest v)
        // to maximize meshlet-to-meshlet locality; fall back to next unemitted triangle.
        let mut seed_tri = None;
        let mut inspected = 0usize;
        let mut best_fv: Option<usize> = None;
        let mut best_fv_key = (u32::MAX, u32::MAX);
        let mut idx = frontier.len();
        while idx > 0 && inspected < 64 {
            idx -= 1;
            let fv = frontier[idx] as usize;
            let ld = live_deg[fv];
            if ld == 0 {
                frontier_in[fv] = false;
                frontier.swap_remove(idx);
                continue;
            }
            inspected += 1;
            let key = (ld, fv as u32);
            if key < best_fv_key {
                best_fv_key = key;
                best_fv = Some(fv);
            }
        }
        if let Some(fv) = best_fv {
            let end = v_off[fv + 1] as usize;
            let mut cur = v_first[fv] as usize;
            while cur < end && tri_emitted[v_tris[cur] as usize] {
                cur += 1;
            }
            v_first[fv] = cur as u32;
            v_cursor[fv] = cur as u32;
            if cur < end {
                seed_tri = Some(v_tris[cur] as usize);
            }
        }
        let seed = match seed_tri {
            Some(t) => t,
            None => {
                while seed_tri_cursor < ntris && tri_emitted[seed_tri_cursor] {
                    seed_tri_cursor += 1;
                }
                seed_tri_cursor
            }
        };

        add_tri(
            seed,
            &mut m_verts,
            &mut m_tris,
            &mut tri_emitted,
            &mut remaining_tris,
            &mut live_deg,
            &mut v_in_meshlet,
            &mut v_local_order,
            &mut v_cursor,
            &mut t_cand_gen,
            cur_gen,
            &mut cand_tris,
        );

        let mut min_dense_v = m_verts[0];
        for &dv in &m_verts[1..] {
            if dv < min_dense_v {
                min_dense_v = dv;
            }
        }

        while m_tris.len() < MAX_MESHLET_TRIS {
            let mut best_cand_pos = None;
            let mut best_score = i64::MIN;
            let m_vlen = m_verts.len();
            let mut ci = 0usize;
            while ci < cand_tris.len() {
                let ti = cand_tris[ci] as usize;
                if tri_emitted[ti] {
                    cand_tris.swap_remove(ci);
                    continue;
                }
                let t = tri_dense[ti];
                let mut new_v = 0usize;
                let mut oldest = u8::MAX;
                let mut finishes = 0i64;
                let mut max_span = 0u32;
                let [ta, tb, tc_v] = t;
                if ta != tb && tb != tc_v && ta != tc_v {
                    for dv in [ta, tb, tc_v] {
                        let vi = dv as usize;
                        if v_in_meshlet[vi] == cur_gen {
                            let ord = v_local_order[vi];
                            if ord < oldest {
                                oldest = ord;
                            }
                            if live_deg[vi] == 1 {
                                finishes += 1;
                            }
                        } else {
                            new_v += 1;
                            let span = dv.abs_diff(min_dense_v);
                            if span > max_span {
                                max_span = span;
                            }
                        }
                    }
                } else {
                    let (uv, n) = tri_unique_verts(t);
                    for &dv in &uv[..n] {
                        let vi = dv as usize;
                        if v_in_meshlet[vi] == cur_gen {
                            let ord = v_local_order[vi];
                            if ord < oldest {
                                oldest = ord;
                            }
                            if live_deg[vi] == 1 {
                                finishes += 1;
                            }
                        } else {
                            new_v += 1;
                            let span = dv.abs_diff(min_dense_v);
                            if span > max_span {
                                max_span = span;
                            }
                        }
                    }
                }
                if m_vlen + new_v <= MAX_MESHLET_VERTS {
                    let base = match new_v {
                        0 => 4_000_000i64,
                        1 => 2_000_000i64,
                        2 => 1_000_000i64,
                        _ => 0i64,
                    };
                    // Prefer 0-new-vert triangles, finishing boundary vertices, concentric BFS
                    // locality (small `oldest`), and compact global vertex spans.
                    let score = base + finishes * 8192
                        - i64::from(oldest) * 1024
                        - i64::from(max_span.min(4096));
                    if score > best_score {
                        best_score = score;
                        best_cand_pos = Some(ci);
                    }
                    ci += 1;
                } else {
                    // |M union T| is monotonically non-decreasing as vertices are added to M,
                    // so a triangle exceeding MAX_MESHLET_VERTS now can never fit this meshlet.
                    cand_tris.swap_remove(ci);
                }
            }

            if let Some(cpos) = best_cand_pos {
                let ti = cand_tris.swap_remove(cpos) as usize;
                let old_len = m_verts.len();
                add_tri(
                    ti,
                    &mut m_verts,
                    &mut m_tris,
                    &mut tri_emitted,
                    &mut remaining_tris,
                    &mut live_deg,
                    &mut v_in_meshlet,
                    &mut v_local_order,
                    &mut v_cursor,
                    &mut t_cand_gen,
                    cur_gen,
                    &mut cand_tris,
                );
                for &dv in &m_verts[old_len..] {
                    if dv < min_dense_v {
                        min_dense_v = dv;
                    }
                }
                continue;
            }

            // Refill candidates from any meshlet vertex that hit the hub cap earlier.
            let mut refilled = false;
            for &dv in &m_verts {
                let vi = dv as usize;
                if live_deg[vi] > 0
                    && (v_cursor[vi] as usize) < (v_off[vi + 1] as usize)
                    && push_vertex_candidates(
                        vi,
                        &v_off,
                        &v_tris,
                        &mut v_cursor,
                        &tri_emitted,
                        &mut t_cand_gen,
                        cur_gen,
                        &mut cand_tris,
                        64,
                    )
                {
                    refilled = true;
                }
            }
            if refilled {
                continue;
            }

            // Pack adjacent tiny disconnected components (e.g. small CAD boxes) into the same
            // meshlet when plenty of vertex/triangle headroom remains and vertex IDs are nearby.
            if remaining_tris > 0 && m_verts.len() <= 40 && m_tris.len() <= 100 {
                while seed_tri_cursor < ntris && tri_emitted[seed_tri_cursor] {
                    seed_tri_cursor += 1;
                }
                if seed_tri_cursor < ntris {
                    let (uv, n) = tri_unique_verts(tri_dense[seed_tri_cursor]);
                    let mut new_v = 0usize;
                    let mut near = true;
                    for &dv in &uv[..n] {
                        if v_in_meshlet[dv as usize] != cur_gen {
                            new_v += 1;
                            if dv.abs_diff(min_dense_v) > 256 {
                                near = false;
                            }
                        }
                    }
                    if near && m_verts.len() + new_v <= MAX_MESHLET_VERTS {
                        let old_len = m_verts.len();
                        add_tri(
                            seed_tri_cursor,
                            &mut m_verts,
                            &mut m_tris,
                            &mut tri_emitted,
                            &mut remaining_tris,
                            &mut live_deg,
                            &mut v_in_meshlet,
                            &mut v_local_order,
                            &mut v_cursor,
                            &mut t_cand_gen,
                            cur_gen,
                            &mut cand_tris,
                        );
                        for &dv in &m_verts[old_len..] {
                            if dv < min_dense_v {
                                min_dense_v = dv;
                            }
                        }
                        continue;
                    }
                }
            }
            break;
        }

        // Push remaining live boundary vertices onto the frontier and rewind their cursors
        // to the monotonically advancing first unemitted incident triangle.
        for &dv in &m_verts {
            let vi = dv as usize;
            if live_deg[vi] > 0 {
                let end = v_off[vi + 1] as usize;
                let mut c = v_first[vi] as usize;
                while c < end && tri_emitted[v_tris[c] as usize] {
                    c += 1;
                }
                v_first[vi] = c as u32;
                v_cursor[vi] = c as u32;
                if !frontier_in[vi] {
                    frontier_in[vi] = true;
                    frontier.push(dv);
                }
            }
        }

        encode_one_meshlet_strips(
            &mut m_verts,
            &m_tris,
            &tri_dense,
            &d2g,
            &mut v_local_id,
            &mut edge_map,
            &mut hdr_vcounts,
            &mut hdr_tcounts,
            &mut meshlet_bases,
            &mut meshlet_gaps,
            &mut prev_base,
            &mut cmds,
            &mut local_deltas,
            &mut emitted_indices,
        );
    }

    let num_meshlets = hdr_vcounts.len();
    let mut hdr_bytes = Vec::with_capacity(num_meshlets * 2);
    hdr_bytes.extend_from_slice(&hdr_vcounts);
    hdr_bytes.extend_from_slice(&hdr_tcounts);

    let mut payload = Vec::with_capacity(ntris + 64);
    write_u32_le(&mut payload, num_meshlets as u32);
    write_rans_or_raw(&hdr_bytes, recoil, &mut payload);
    encode_u32s_with_recoil(&meshlet_bases, &mut payload, recoil);
    encode_u32s_with_recoil(&meshlet_gaps, &mut payload, recoil);
    write_rans_or_raw(&cmds, recoil, &mut payload);
    write_u32_le(&mut payload, local_deltas.len() as u32);
    if !local_deltas.is_empty() {
        write_rans_or_raw(&local_deltas, recoil, &mut payload);
    }

    (payload, emitted_indices)
}

#[allow(clippy::too_many_arguments)]
fn decode_meshlet_strip_loop<F: RawIndexFmt, const NEED_U32: bool>(
    vcounts: &[u8],
    tcounts: &[u8],
    bases: &[u32],
    gaps: &[u32],
    cmds: &[u8],
    local_deltas: &[u8],
    max_val: u32,
    ntris: usize,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let num_meshlets = vcounts.len();
    let count = ntris * 3;
    let raw_len = count.checked_mul(F::ELEM_SIZE).ok_or("idx overflow")?;
    let mut raw = try_vec_zeroed(raw_len, 0u8)?;
    let mut indices = if NEED_U32 {
        try_vec_zeroed(count, 0u32)?
    } else {
        Vec::new()
    };

    let mut local_verts = [0u32; MAX_MESHLET_VERTS];
    let mut prev_base = 0u32;
    let mut gap_idx = 0usize;
    let mut cmd_idx = 0usize;
    let mut delta_idx = 0usize;
    let max_val_u64 = u64::from(max_val);

    for m in 0..num_meshlets {
        let vc_u8 = vcounts[m];
        let vc = usize::from(vc_u8);
        let tc = usize::from(tcounts[m]);

        let base = prev_base.wrapping_add(unzigzag_u32(bases[m]) as u32);
        prev_base = base;
        let m_gaps = &gaps[gap_idx..gap_idx + (vc - 1)];
        gap_idx += vc - 1;
        // `vc <= 64`, so summing `1 + gap` in `u64` cannot overflow `u64`;
        // strict monotonicity means checking the final value validates all `0..vc`.
        let mut g = u64::from(base);
        local_verts[0] = base;
        for (dst, &gap) in local_verts[1..vc].iter_mut().zip(m_gaps.iter()) {
            g += 1 + u64::from(gap);
            *dst = g as u32;
        }
        if g > max_val_u64 {
            return Err(if g > u64::from(u32::MAX) {
                "idx meshlet gap overflow"
            } else {
                "idx range"
            });
        }

        let mut branch_edges = [(0u8, 0u8); BRANCH_SLOTS];
        let mut bhead = 0usize;
        let mut has_prev = false;
        let mut p0 = 0u8;
        let mut p1 = 0u8;
        let mut p2 = 0u8;
        let mut last_side = false;

        let m_cmds = &cmds[cmd_idx..cmd_idx + tc];
        let m_raw = &mut raw[cmd_idx * F::TRI_BYTES..(cmd_idx + tc) * F::TRI_BYTES];
        let m_idx = if NEED_U32 {
            &mut indices[cmd_idx * 3..(cmd_idx + tc) * 3]
        } else {
            &mut []
        };
        let mut idx_tris = m_idx.chunks_exact_mut(3);
        cmd_idx += tc;

        for (&cmd, rdst) in m_cmds.iter().zip(m_raw.chunks_exact_mut(F::TRI_BYTES)) {
            match cmd {
                0..=5 => {
                    if !has_prev {
                        return Err("idx meshlet strip");
                    }
                    let is_flip = cmd < 3;
                    let sub = if is_flip { cmd } else { cmd - 3 };
                    let chosen_side = last_side ^ is_flip;
                    let (e0, e1, pred, unused) = if chosen_side {
                        (p0, p2, p0, (p2, p1))
                    } else {
                        (p2, p1, p1, (p0, p2))
                    };
                    let v = match sub {
                        0 => (pred + 1) & 63,
                        1 => pred.wrapping_sub(1) & 63,
                        _ => {
                            let d = *local_deltas.get(delta_idx).ok_or("idx meshlet delta eof")?;
                            delta_idx += 1;
                            pred.wrapping_add(d) & 63
                        }
                    };
                    if v >= vc_u8 {
                        return Err("idx meshlet vert");
                    }
                    branch_edges[bhead & (BRANCH_SLOTS - 1)] = unused;
                    bhead += 1;
                    p0 = e0;
                    p1 = e1;
                    p2 = v;
                    last_side = chosen_side;
                }
                6..=13 => {
                    let s = usize::from(cmd - 6);
                    // `s < 8 == BRANCH_SLOTS`, so `s >= bhead` is exact for `s >= bhead.min(BRANCH_SLOTS)`.
                    if s >= bhead {
                        return Err("idx meshlet branch");
                    }
                    let (e0, e1) =
                        branch_edges[bhead.wrapping_sub(1).wrapping_sub(s) & (BRANCH_SLOTS - 1)];
                    let d = *local_deltas.get(delta_idx).ok_or("idx meshlet delta eof")?;
                    delta_idx += 1;
                    let v = e0.wrapping_add(d) & 63;
                    if v >= vc_u8 {
                        return Err("idx meshlet vert");
                    }
                    p0 = e0;
                    p1 = e1;
                    p2 = v;
                    last_side = false;
                    has_prev = true;
                }
                CMD_RESTART => {
                    let Some(&[a, db, dc]) = local_deltas.get(delta_idx..delta_idx + 3) else {
                        return Err("idx meshlet delta eof");
                    };
                    delta_idx += 3;
                    let b = a.wrapping_add(db) & 63;
                    let c = a.wrapping_add(dc) & 63;
                    if a >= vc_u8 || b >= vc_u8 || c >= vc_u8 {
                        return Err("idx meshlet vert");
                    }
                    branch_edges[bhead & (BRANCH_SLOTS - 1)] = (b, a);
                    bhead += 1;
                    p0 = a;
                    p1 = b;
                    p2 = c;
                    last_side = false;
                    has_prev = true;
                }
                _ => return Err("idx meshlet cmd"),
            }

            let ga = local_verts[(p0 & 63) as usize];
            let gb = local_verts[(p1 & 63) as usize];
            let gc = local_verts[(p2 & 63) as usize];
            F::write_tri(rdst, ga, gb, gc);
            if NEED_U32 {
                if let Some(idst) = idx_tris.next() {
                    idst[0] = ga;
                    idst[1] = gb;
                    idst[2] = gc;
                }
            }
        }
    }

    if delta_idx != local_deltas.len() || gap_idx != gaps.len() || cmd_idx != ntris {
        return Err("idx unused");
    }

    Ok((raw, indices))
}

fn prepare_meshlet_strip<'a>(
    payload: &'a [u8],
    comp_type: u32,
    count: usize,
    allow_par: bool,
) -> Result<PreparedIndicesKind<'a>, &'static str> {
    let elem_size = comp_elem_size(comp_type)?;
    let _comp_max = comp_max_val(comp_type)?;
    if count == 0 || !count.is_multiple_of(3) {
        return Err("idx meshlet count");
    }
    let _raw_bytes_len = count.checked_mul(elem_size).ok_or("idx overflow")?;
    let ntris = count / 3;

    let mut pos = 0usize;
    let num_meshlets = read_u32_le(payload, &mut pos)? as usize;
    if num_meshlets == 0 || num_meshlets > ntris {
        return Err("idx meshlet count");
    }

    let hdr_len = num_meshlets.checked_mul(2).ok_or("idx meshlet hdr")?;
    let hdr = read_rans_or_raw(payload, &mut pos, hdr_len, allow_par)?;
    let hdr_slice = hdr.as_slice();
    let vcounts = &hdr_slice[..num_meshlets];
    let tcounts = &hdr_slice[num_meshlets..];

    let mut total_tris = 0usize;
    let mut total_verts = 0usize;
    for (&vc_u8, &tc_u8) in vcounts.iter().zip(tcounts.iter()) {
        let vc = usize::from(vc_u8);
        let tc = usize::from(tc_u8);
        if vc == 0 || vc > MAX_MESHLET_VERTS || tc == 0 || tc > MAX_MESHLET_TRIS {
            return Err("idx meshlet bounds");
        }
        if vc > tc * 3 {
            return Err("idx meshlet verts");
        }
        total_tris = total_tris.checked_add(tc).ok_or("idx meshlet tris")?;
        total_verts = total_verts.checked_add(vc).ok_or("idx meshlet verts")?;
    }
    if total_tris != ntris {
        return Err("idx meshlet tris");
    }

    let bases = decode_u32s_at_with_par(payload, &mut pos, num_meshlets, allow_par)?;
    let gap_count = total_verts - num_meshlets;
    let gaps = decode_u32s_at_with_par(payload, &mut pos, gap_count, allow_par)?;

    let cmds = read_rans_or_raw(payload, &mut pos, ntris, allow_par)?;

    let delta_count = read_u32_le(payload, &mut pos)? as usize;
    if delta_count > count {
        return Err("idx meshlet deltas");
    }
    let local_deltas = if delta_count > 0 {
        read_rans_or_raw(payload, &mut pos, delta_count, allow_par)?
    } else {
        ByteStream::Borrowed(&[])
    };

    if pos != payload.len() {
        return Err("idx trailing");
    }
    if local_deltas.as_slice().iter().any(|&d| d >= 64) {
        return Err("idx meshlet delta");
    }

    Ok(PreparedIndicesKind::MeshletStrip {
        hdr,
        num_meshlets,
        bases,
        gaps,
        cmds,
        local_deltas,
    })
}

// ---------------------------------------------------------------------------
// Public encode / decode & triangle-winding verification
// ---------------------------------------------------------------------------

/// Encode raw glTF index bytes (`u8`/`u16`/`u32` or non-indexed `comp_type == 0`),
/// returning `(codec, payload, decoded_order)` where `decoded_order` is the exact
/// `Vec<u32>` emitted by [`decode_indices`] so [`build_pred_plan`] stays identical
/// between encoder and decoder even when `IDX_MESHLET_STRIP` reorders triangles.
pub fn encode_indices_with_options(
    raw: &[u8],
    comp_type: u32,
    mode: u32,
    index_mode: IndexMode,
    recoil: RecoilConfig,
) -> Result<(u8, Vec<u8>, Vec<u32>), &'static str> {
    if comp_type == 0 {
        if !raw.is_empty() {
            return Err("idx non-empty");
        }
        return Ok((IDX_EMPTY, Vec::new(), Vec::new()));
    }
    let indices = parse_raw_indices(raw, comp_type)?;
    if mode == DRAW_TRIANGLES && !indices.is_empty() && indices.len().is_multiple_of(3) {
        match index_mode {
            IndexMode::FifoOnly => {
                let payload = encode_fifo_hwm(&indices, recoil);
                Ok((IDX_FIFO_HWM, payload, indices))
            }
            IndexMode::Meshlets => {
                let (payload, emitted) = encode_meshlet_strip(&indices, recoil);
                Ok((IDX_MESHLET_STRIP, payload, emitted))
            }
            IndexMode::Auto => {
                let fifo = encode_fifo_hwm(&indices, recoil);
                let delta = encode_delta(&indices, recoil);
                let best_fast_len = fifo.len().min(delta.len());
                let ntris = indices.len() / 3;
                // Skip full meshlet strip partitioning when a fast stream is already
                // smaller than the 31-byte minimum meshlet framing or <= 0.35 B/tri.
                let skip_meshlet =
                    best_fast_len < 31 || (best_fast_len as u64) * 20 <= (ntris as u64) * 7;
                if skip_meshlet {
                    if fifo.len() <= delta.len() {
                        Ok((IDX_FIFO_HWM, fifo, indices))
                    } else {
                        Ok((IDX_DELTA, delta, indices))
                    }
                } else {
                    let (meshlet, emitted) = encode_meshlet_strip(&indices, recoil);
                    if meshlet.len() <= fifo.len() && meshlet.len() <= delta.len() {
                        Ok((IDX_MESHLET_STRIP, meshlet, emitted))
                    } else if fifo.len() <= delta.len() {
                        Ok((IDX_FIFO_HWM, fifo, indices))
                    } else {
                        Ok((IDX_DELTA, delta, indices))
                    }
                }
            }
        }
    } else {
        let payload = encode_delta(&indices, recoil);
        Ok((IDX_DELTA, payload, indices))
    }
}

/// Encode raw glTF index bytes (`u8`/`u16`/`u32` or non-indexed `comp_type == 0`),
/// preserving exact index values and exact order.
pub fn encode_indices(
    raw: &[u8],
    comp_type: u32,
    draw_mode: u32,
) -> Result<(u8, Vec<u8>), &'static str> {
    let (codec, payload, _) = encode_indices_with_options(
        raw,
        comp_type,
        draw_mode,
        IndexMode::FifoOnly,
        RecoilConfig::auto(),
    )?;
    Ok((codec, payload))
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexPlanMode {
    None,
    Neighbor,
    Full,
}

enum PreparedIndicesKind<'a> {
    Empty,
    FifoHwm {
        cmds: ByteStream<'a>,
        aux_packed: ByteStream<'a>,
        aux_count: usize,
        miss_u32s: Vec<u32>,
    },
    Delta {
        deltas: Vec<u32>,
    },
    MeshletStrip {
        hdr: ByteStream<'a>,
        num_meshlets: usize,
        bases: Vec<u32>,
        gaps: Vec<u32>,
        cmds: ByteStream<'a>,
        local_deltas: ByteStream<'a>,
    },
}

pub(crate) struct PreparedIndices<'a> {
    comp_type: u32,
    count: usize,
    kind: PreparedIndicesKind<'a>,
}

/// Phase 1 of two-stage index decode: parses headers, validates payload bounds and
/// trailing bytes, and decodes ONLY the entropy streams so callers can run index
/// entropy decode in parallel with attribute entropy decodes.
pub(crate) fn prepare_indices_decode_with_par<'a>(
    codec: u8,
    payload: &'a [u8],
    comp_type: u32,
    count: u32,
    allow_par: bool,
) -> Result<PreparedIndices<'a>, &'static str> {
    let count_usize = count as usize;
    if count_usize > MAX_ELEMS {
        return Err("idx count");
    }
    let kind = match codec {
        IDX_EMPTY => {
            if comp_type != 0 || count != 0 || !payload.is_empty() {
                return Err("idx empty");
            }
            PreparedIndicesKind::Empty
        }
        IDX_FIFO_HWM => prepare_fifo_hwm(payload, comp_type, count_usize, allow_par)?,
        IDX_DELTA => prepare_delta(payload, comp_type, count_usize, allow_par)?,
        IDX_MESHLET_STRIP => prepare_meshlet_strip(payload, comp_type, count_usize, allow_par)?,
        _ => return Err("idx codec"),
    };
    Ok(PreparedIndices {
        comp_type,
        count: count_usize,
        kind,
    })
}

fn replay_prepared(
    prep: PreparedIndices<'_>,
    max_val: u32,
    need_u32: bool,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let comp_type = prep.comp_type;
    let count = prep.count;
    match prep.kind {
        PreparedIndicesKind::Empty => Ok((Vec::new(), Vec::new())),
        PreparedIndicesKind::FifoHwm {
            cmds,
            aux_packed,
            aux_count,
            miss_u32s,
        } => {
            let cmds = cmds.as_slice();
            let aux_packed = aux_packed.as_slice();
            match (comp_type, need_u32) {
                (COMP_U8, false) => decode_fifo_hwm_loop::<FmtU8, false>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                (COMP_U8, true) => decode_fifo_hwm_loop::<FmtU8, true>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                (COMP_U16, false) => decode_fifo_hwm_loop::<FmtU16, false>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                (COMP_U16, true) => decode_fifo_hwm_loop::<FmtU16, true>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                (COMP_U32, false) => decode_fifo_hwm_loop::<FmtU32, false>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                (COMP_U32, true) => decode_fifo_hwm_loop::<FmtU32, true>(
                    cmds, aux_packed, aux_count, &miss_u32s, max_val, count,
                ),
                _ => Err("idx comp_type"),
            }
        }
        PreparedIndicesKind::Delta { mut deltas } => {
            let raw = match (comp_type, need_u32) {
                (COMP_U8, false) => decode_delta_loop::<FmtU8, false>(&mut deltas, max_val)?,
                (COMP_U8, true) => decode_delta_loop::<FmtU8, true>(&mut deltas, max_val)?,
                (COMP_U16, false) => decode_delta_loop::<FmtU16, false>(&mut deltas, max_val)?,
                (COMP_U16, true) => decode_delta_loop::<FmtU16, true>(&mut deltas, max_val)?,
                (COMP_U32, false) => decode_delta_loop::<FmtU32, false>(&mut deltas, max_val)?,
                (COMP_U32, true) => decode_delta_loop::<FmtU32, true>(&mut deltas, max_val)?,
                _ => return Err("idx comp_type"),
            };
            Ok((raw, if need_u32 { deltas } else { Vec::new() }))
        }
        PreparedIndicesKind::MeshletStrip {
            hdr,
            num_meshlets,
            bases,
            gaps,
            cmds,
            local_deltas,
        } => {
            let hdr_slice = hdr.as_slice();
            let vcounts = &hdr_slice[..num_meshlets];
            let tcounts = &hdr_slice[num_meshlets..];
            let cmds = cmds.as_slice();
            let local_deltas = local_deltas.as_slice();
            let ntris = count / 3;
            match (comp_type, need_u32) {
                (COMP_U8, false) => decode_meshlet_strip_loop::<FmtU8, false>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                (COMP_U8, true) => decode_meshlet_strip_loop::<FmtU8, true>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                (COMP_U16, false) => decode_meshlet_strip_loop::<FmtU16, false>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                (COMP_U16, true) => decode_meshlet_strip_loop::<FmtU16, true>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                (COMP_U32, false) => decode_meshlet_strip_loop::<FmtU32, false>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                (COMP_U32, true) => decode_meshlet_strip_loop::<FmtU32, true>(
                    vcounts,
                    tcounts,
                    &bases,
                    &gaps,
                    cmds,
                    local_deltas,
                    max_val,
                    ntris,
                ),
                _ => Err("idx comp_type"),
            }
        }
    }
}

/// Phase 2 of two-stage index decode: replays triangles via tight, non-spilling
/// codec loops (validating every index `< vertex_count`), then builds
/// `Option<PredPlan>` in a dedicated zero-spill pass when requested.
#[allow(dead_code)]
pub(crate) fn finish_indices_with_plan(
    prep: PreparedIndices<'_>,
    vertex_count: u32,
    plan_mode: IndexPlanMode,
) -> Result<(Vec<u8>, Option<PredPlan>), &'static str> {
    if matches!(prep.kind, PreparedIndicesKind::Empty) {
        return Ok((Vec::new(), None));
    }
    let comp_max = comp_max_val(prep.comp_type)?;
    let max_val = resolve_max_val(comp_max, Some(vertex_count), prep.count)?;
    let v_count = vertex_count as usize;
    let effective_mode = if plan_mode == IndexPlanMode::None
        || prep.count == 0
        || !prep.count.is_multiple_of(3)
        || v_count == 0
        || v_count > MAX_ELEMS
    {
        IndexPlanMode::None
    } else {
        plan_mode
    };

    let comp_type = prep.comp_type;
    let (raw, _) = replay_prepared(prep, max_val, false)?;
    let plan = match effective_mode {
        IndexPlanMode::None => None,
        IndexPlanMode::Neighbor => Some(match comp_type {
            COMP_U8 => try_build_pred_plan_neighbor_src(RawU8Tris(&raw), v_count)?,
            COMP_U16 => try_build_pred_plan_neighbor_src(RawU16Tris(&raw), v_count)?,
            COMP_U32 => try_build_pred_plan_neighbor_src(RawU32Tris(&raw), v_count)?,
            _ => return cold_err("idx comp_type"),
        }),
        IndexPlanMode::Full => Some(match comp_type {
            COMP_U8 => try_build_pred_plan_src(RawU8Tris(&raw), v_count)?,
            COMP_U16 => try_build_pred_plan_src(RawU16Tris(&raw), v_count)?,
            COMP_U32 => try_build_pred_plan_src(RawU32Tris(&raw), v_count)?,
            _ => return cold_err("idx comp_type"),
        }),
    };
    Ok((raw, plan))
}

fn decode_indices_inner(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
    vertex_bound: Option<u32>,
    need_u32: bool,
    allow_par: bool,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let prep = prepare_indices_decode_with_par(codec, payload, comp_type, count, allow_par)?;
    if matches!(prep.kind, PreparedIndicesKind::Empty) {
        return Ok((Vec::new(), Vec::new()));
    }
    let comp_max = comp_max_val(prep.comp_type)?;
    let max_val = resolve_max_val(comp_max, vertex_bound, prep.count)?;
    replay_prepared(prep, max_val, need_u32)
}

/// Decode an encoded index payload into raw glTF bytes and optionally `Vec<u32>`
/// (returns an empty `Vec<u32>` when `need_u32` is `false`).
pub fn decode_indices_with_u32(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
    need_u32: bool,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    decode_indices_inner(codec, payload, comp_type, count, None, need_u32, true)
}

/// Decode an encoded index payload while validating every index `< vertex_count`
/// inside the decode loop, returning an empty `Vec<u32>` when `need_u32` is `false`.
pub fn decode_indices_bounded(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
    vertex_count: u32,
    need_u32: bool,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    decode_indices_inner(
        codec,
        payload,
        comp_type,
        count,
        Some(vertex_count),
        need_u32,
        true,
    )
}

#[allow(dead_code)]
pub(crate) fn decode_indices_bounded_with_par(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
    vertex_count: u32,
    need_u32: bool,
    allow_par: bool,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    decode_indices_inner(
        codec,
        payload,
        comp_type,
        count,
        Some(vertex_count),
        need_u32,
        allow_par,
    )
}

/// Decode an encoded index payload back into both raw glTF bytes and `Vec<u32>`.
pub fn decode_indices(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    count: u32,
) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    decode_indices_with_u32(codec, payload, comp_type, count, true)
}

#[inline]
fn canonical_oriented_tri(a: u32, b: u32, c: u32) -> (u32, u32, u32) {
    let r0 = (a, b, c);
    let r1 = (b, c, a);
    let r2 = (c, a, b);
    r0.min(r1).min(r2)
}

/// Check whether two triangle index buffers represent the exact same multiset
/// of oriented triangles (matching exact vertex IDs, multiplicity, and cyclic
/// winding `(a, b, c) == (b, c, a) == (c, a, b)`).
pub fn triangles_winding_equal(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() || !a.len().is_multiple_of(3) {
        return false;
    }
    if a == b {
        return true;
    }
    let ntris = a.len() / 3;
    let mut ca = Vec::with_capacity(ntris);
    for t in a.chunks_exact(3) {
        ca.push(canonical_oriented_tri(t[0], t[1], t[2]));
    }
    let mut cb = Vec::with_capacity(ntris);
    for t in b.chunks_exact(3) {
        cb.push(canonical_oriented_tri(t[0], t[1], t[2]));
    }
    ca.sort_unstable();
    cb.sort_unstable();
    ca == cb
}

// ---------------------------------------------------------------------------
// PredPlan (deterministic causal spatial vertex prediction order)
// ---------------------------------------------------------------------------

#[inline(always)]
fn edge_hash(lo: u32, hi: u32) -> usize {
    (lo.wrapping_mul(0x9E37_79B1) ^ hi.wrapping_mul(0x85EB_CA6B)) as usize & 4095
}

trait EdgeCache {
    fn lookup(&self, lo: u32, hi: u32) -> Option<u32>;
    fn insert_tri(&mut self, a: u32, b: u32, c: u32);
}

struct NoEdgeCache;
impl EdgeCache for NoEdgeCache {
    #[inline(always)]
    fn lookup(&self, _lo: u32, _hi: u32) -> Option<u32> {
        None
    }

    #[inline(always)]
    fn insert_tri(&mut self, _a: u32, _b: u32, _c: u32) {}
}

/// Exact open-addressed emulation of the 4096-slot direct-mapped edge cache for
/// small primitives: keyed by the exact 12-bit `edge_hash(lo, hi) & 4095` slot so
/// collision evictions stay 100% bit-exact with the full 4096-entry table.
/// `slot_h1` stores `edge_hash + 1` in `1..=4096`, leaving `0` as empty for zero-init.
#[derive(Clone, Copy)]
struct SmallEdgeEntry {
    key: u64,
    opp: u32,
    slot_h1: u16,
    _pad: u16,
}

const EMPTY_SMALL_EDGE: SmallEdgeEntry = SmallEdgeEntry {
    key: 0,
    opp: 0,
    slot_h1: 0,
    _pad: 0,
};

struct SmallEdgeCache<'a, const N: usize> {
    table: &'a mut [SmallEdgeEntry; N],
}

impl<const N: usize> SmallEdgeCache<'_, N> {
    #[inline(always)]
    fn insert_ordered(&mut self, p: u32, q: u32, opp: u32) {
        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
        let h = edge_hash(lo, hi);
        let h1 = (h as u16) + 1;
        let key = pack_edge_u64(lo, hi);
        let mask = N - 1;
        let mut idx = h & mask;
        loop {
            let sh = self.table[idx].slot_h1;
            if sh == h1 || sh == 0 {
                self.table[idx] = SmallEdgeEntry {
                    key,
                    opp,
                    slot_h1: h1,
                    _pad: 0,
                };
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

impl<const N: usize> EdgeCache for SmallEdgeCache<'_, N> {
    #[inline(always)]
    fn lookup(&self, lo: u32, hi: u32) -> Option<u32> {
        let h = edge_hash(lo, hi);
        let h1 = (h as u16) + 1;
        let key = pack_edge_u64(lo, hi);
        let mask = N - 1;
        let mut idx = h & mask;
        loop {
            let e = self.table[idx];
            if e.slot_h1 == h1 {
                return if e.key == key { Some(e.opp) } else { None };
            }
            if e.slot_h1 == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    fn insert_tri(&mut self, a: u32, b: u32, c: u32) {
        self.insert_ordered(a, b, c);
        self.insert_ordered(b, c, a);
        self.insert_ordered(c, a, b);
    }
}

trait TriSource {
    fn ntris(&self) -> usize;
    fn for_each_tri<F: FnMut(u32, u32, u32) -> Result<bool, &'static str>>(
        &self,
        f: F,
    ) -> Result<(), &'static str>;
}

impl TriSource for &[u32] {
    #[inline(always)]
    fn ntris(&self) -> usize {
        self.len() / 3
    }

    #[inline(always)]
    fn for_each_tri<F: FnMut(u32, u32, u32) -> Result<bool, &'static str>>(
        &self,
        mut f: F,
    ) -> Result<(), &'static str> {
        for tri in self.chunks_exact(3) {
            if f(tri[0], tri[1], tri[2])? {
                break;
            }
        }
        Ok(())
    }
}

struct RawU8Tris<'a>(&'a [u8]);
impl TriSource for RawU8Tris<'_> {
    #[inline(always)]
    fn ntris(&self) -> usize {
        self.0.len() / 3
    }

    #[inline(always)]
    fn for_each_tri<F: FnMut(u32, u32, u32) -> Result<bool, &'static str>>(
        &self,
        mut f: F,
    ) -> Result<(), &'static str> {
        for tri in self.0.chunks_exact(3) {
            if f(u32::from(tri[0]), u32::from(tri[1]), u32::from(tri[2]))? {
                break;
            }
        }
        Ok(())
    }
}

struct RawU16Tris<'a>(&'a [u8]);
impl TriSource for RawU16Tris<'_> {
    #[inline(always)]
    fn ntris(&self) -> usize {
        self.0.len() / 6
    }

    #[inline(always)]
    fn for_each_tri<F: FnMut(u32, u32, u32) -> Result<bool, &'static str>>(
        &self,
        mut f: F,
    ) -> Result<(), &'static str> {
        for tri in self.0.chunks_exact(6) {
            let a = u32::from(u16::from_le_bytes([tri[0], tri[1]]));
            let b = u32::from(u16::from_le_bytes([tri[2], tri[3]]));
            let c = u32::from(u16::from_le_bytes([tri[4], tri[5]]));
            if f(a, b, c)? {
                break;
            }
        }
        Ok(())
    }
}

struct RawU32Tris<'a>(&'a [u8]);
impl TriSource for RawU32Tris<'_> {
    #[inline(always)]
    fn ntris(&self) -> usize {
        self.0.len() / 12
    }

    #[inline(always)]
    fn for_each_tri<F: FnMut(u32, u32, u32) -> Result<bool, &'static str>>(
        &self,
        mut f: F,
    ) -> Result<(), &'static str> {
        for tri in self.0.chunks_exact(12) {
            let a = u32::from_le_bytes([tri[0], tri[1], tri[2], tri[3]]);
            let b = u32::from_le_bytes([tri[4], tri[5], tri[6], tri[7]]);
            let c = u32::from_le_bytes([tri[8], tri[9], tri[10], tri[11]]);
            if f(a, b, c)? {
                break;
            }
        }
        Ok(())
    }
}

/// 4096-slot L1d-resident direct-mapped edge cache for `v_count <= 65_536` (`32 KiB`,
/// 1 cache line per lookup/insert). Low 32 bits store `(lo << 16) | hi` (always `>= 1`
/// since `lo < hi <= 65_535`, leaving `0` as empty); high 32 bits store `opp`.
/// Collision/eviction behavior is 100% bit-exact with [`FullEdgeCache`].
struct CompactEdgeCache {
    slots: Box<[u64; 4096]>,
}

impl CompactEdgeCache {
    fn new() -> Self {
        let slots: Box<[u64; 4096]> = vec![0u64; 4096]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self { slots }
    }

    #[inline(always)]
    fn insert_ordered(&mut self, p: u32, q: u32, opp: u32) {
        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
        let h = edge_hash(lo, hi);
        self.slots[h] = (u64::from(opp) << 32) | u64::from((lo << 16) | hi);
    }
}

impl EdgeCache for CompactEdgeCache {
    #[inline(always)]
    fn lookup(&self, lo: u32, hi: u32) -> Option<u32> {
        let h = edge_hash(lo, hi);
        let entry = self.slots[h];
        if (entry as u32) == ((lo << 16) | hi) {
            Some((entry >> 32) as u32)
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert_tri(&mut self, a: u32, b: u32, c: u32) {
        self.insert_ordered(a, b, c);
        self.insert_ordered(b, c, a);
        self.insert_ordered(c, a, b);
    }
}

#[derive(Clone, Copy)]
struct FullEdgeEntry {
    key: u64,
    opp: u32,
    _pad: u32,
}

const EMPTY_FULL_EDGE: FullEdgeEntry = FullEdgeEntry {
    key: 0,
    opp: 0,
    _pad: 0,
};

/// 4096-slot direct-mapped AoS edge cache (`edges` stores `((lo as u64) << 32) | hi`,
/// which is always `>= 1` since `lo < hi`, so `0` is empty) with 1 cache line and
/// 1 allocation per table and statically sized box so `& 4095` indexing elides bounds checks.
struct FullEdgeCache {
    slots: Box<[FullEdgeEntry; 4096]>,
}

impl FullEdgeCache {
    fn new() -> Self {
        let slots: Box<[FullEdgeEntry; 4096]> = vec![EMPTY_FULL_EDGE; 4096]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self { slots }
    }

    #[inline(always)]
    fn insert_ordered(&mut self, p: u32, q: u32, opp: u32) {
        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
        let h = edge_hash(lo, hi);
        self.slots[h] = FullEdgeEntry {
            key: pack_edge_u64(lo, hi),
            opp,
            _pad: 0,
        };
    }
}

impl EdgeCache for FullEdgeCache {
    #[inline(always)]
    fn lookup(&self, lo: u32, hi: u32) -> Option<u32> {
        let h = edge_hash(lo, hi);
        let e = self.slots[h];
        if e.key == pack_edge_u64(lo, hi) {
            Some(e.opp)
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert_tri(&mut self, a: u32, b: u32, c: u32) {
        self.insert_ordered(a, b, c);
        self.insert_ordered(b, c, a);
        self.insert_ordered(c, a, b);
    }
}

#[inline(always)]
fn para_or_mid<C: EdgeCache>(cache: &C, u: u32, v: u32, w: u32) -> PredOp {
    if u != v {
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        if let Some(opp) = cache.lookup(lo, hi) {
            return PredOp::new(w, 3, u, v, opp);
        }
    }
    PredOp::new(w, 2, u, v, 0)
}

fn build_pred_plan_with_cache<S: TriSource, C: EdgeCache>(
    src: S,
    v_count: usize,
    cache: &mut C,
) -> Result<PredPlan, &'static str> {
    let mut seen_buf = try_vec_zeroed(v_count, false)?;
    let seen = &mut seen_buf[..v_count];
    let mut ops = try_vec_zeroed(v_count, PredOp::new(0, 0, 0, 0, 0))?;
    let mut ops_iter = ops.iter_mut();

    src.for_each_tri(|a, b, c| {
        let (au, bu, cu) = (a as usize, b as usize, c as usize);
        if au.max(bu).max(cu) >= seen.len() {
            return cold_err("idx range");
        }
        let mut sa = seen[au];
        let mut sb = seen[bu];
        let sc = seen[cu];

        if !(sa & sb & sc) {
            // (u = a, v = b, w = c)
            if !sc {
                let op = if sa && sb {
                    para_or_mid(cache, a, b, c)
                } else if sa {
                    PredOp::new(c, 1, a, 0, 0)
                } else if sb {
                    PredOp::new(c, 1, b, 0, 0)
                } else {
                    PredOp::new(c, 0, 0, 0, 0)
                };
                seen[cu] = true;
                if let Some(slot) = ops_iter.next() {
                    *slot = op;
                }
                sa |= a == c;
                sb |= b == c;
            }

            // (u = b, v = c, w = a): seen[cu] is guaranteed true.
            if !sa {
                let op = if sb {
                    para_or_mid(cache, b, c, a)
                } else {
                    PredOp::new(a, 1, c, 0, 0)
                };
                seen[au] = true;
                if let Some(slot) = ops_iter.next() {
                    *slot = op;
                }
                sb |= b == a;
            }

            // (u = c, v = a, w = b): both seen[cu] and seen[au] are guaranteed true.
            if !sb {
                let op = para_or_mid(cache, c, a, b);
                seen[bu] = true;
                if let Some(slot) = ops_iter.next() {
                    *slot = op;
                }
            }

            if ops_iter.len() == 0 {
                return Ok(true);
            }
        }

        if (a != b) & (b != c) & (a != c) {
            cache.insert_tri(a, b, c);
        }
        Ok(false)
    })?;

    if ops_iter.len() > 0 {
        for (v, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                if let Some(slot) = ops_iter.next() {
                    *slot = PredOp::new(v as u32, 0, 0, 0, 0);
                }
            }
        }
    }
    debug_assert_eq!(ops_iter.len(), 0);

    Ok(PredPlan { ops })
}

fn try_build_pred_plan_neighbor_src<S: TriSource>(
    src: S,
    v_count: usize,
) -> Result<PredPlan, &'static str> {
    let mut seen_buf = try_vec_zeroed(v_count, false)?;
    let seen = &mut seen_buf[..v_count];
    let mut ops = try_vec_zeroed(v_count, PredOp::new(0, 0, 0, 0, 0))?;
    let mut ops_iter = ops.iter_mut();

    src.for_each_tri(|a, b, c| {
        let (au, bu, cu) = (a as usize, b as usize, c as usize);
        if au.max(bu).max(cu) >= seen.len() {
            return cold_err("idx range");
        }
        let mut sa = seen[au];
        let mut sb = seen[bu];
        let sc = seen[cu];
        if sa & sb & sc {
            return Ok(false);
        }

        // (u = a, v = b, w = c)
        if !sc {
            let op = if sa {
                PredOp::new(c, 1, a, 0, 0)
            } else if sb {
                PredOp::new(c, 1, b, 0, 0)
            } else {
                PredOp::new(c, 0, 0, 0, 0)
            };
            seen[cu] = true;
            if let Some(slot) = ops_iter.next() {
                *slot = op;
            }
            sa |= a == c;
            sb |= b == c;
        }

        // (u = b, v = c, w = a): seen[cu] is guaranteed true.
        if !sa {
            let pred_a = if sb { b } else { c };
            seen[au] = true;
            if let Some(slot) = ops_iter.next() {
                *slot = PredOp::new(a, 1, pred_a, 0, 0);
            }
            sb |= b == a;
        }

        // (u = c, v = a, w = b): both seen[cu] and seen[au] are guaranteed true.
        if !sb {
            seen[bu] = true;
            if let Some(slot) = ops_iter.next() {
                *slot = PredOp::new(b, 1, c, 0, 0);
            }
        }

        Ok(ops_iter.len() == 0)
    })?;

    if ops_iter.len() > 0 {
        for (v, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                if let Some(slot) = ops_iter.next() {
                    *slot = PredOp::new(v as u32, 0, 0, 0, 0);
                }
            }
        }
    }
    debug_assert_eq!(ops_iter.len(), 0);

    Ok(PredPlan { ops })
}

fn try_build_pred_plan_neighbor_inner(
    indices: &[u32],
    v_count: usize,
) -> Result<PredPlan, &'static str> {
    try_build_pred_plan_neighbor_src(indices, v_count)
}

/// Build a neighbor-only prediction plan when caller has already validated all indices `< vertex_count`.
#[allow(dead_code)]
pub(crate) fn build_pred_plan_neighbor_bounded(
    indices: &[u32],
    vertex_count: u32,
) -> Option<PredPlan> {
    let v_count = vertex_count as usize;
    if v_count == 0 || v_count > MAX_ELEMS || indices.is_empty() || !indices.len().is_multiple_of(3)
    {
        return None;
    }
    try_build_pred_plan_neighbor_inner(indices, v_count).ok()
}

/// Build a fast neighbor-only spatial prediction plan over indexed triangles (`mode == 4`).
///
/// Produces bit-exact `(dst, kind >= 1, a)` matching [`build_pred_plan`] without allocating
/// or hashing the parallelogram edge cache, suitable for `OCT_PRED_NEIGHBOR`,
/// `ATTR_QUANT16_PALETTE`, and `ATTR_INT_DELTA`.
pub fn build_pred_plan_neighbor(indices: &[u32], vertex_count: u32) -> Option<PredPlan> {
    let v_count = vertex_count as usize;
    if v_count == 0 || v_count > MAX_ELEMS || indices.is_empty() || !indices.len().is_multiple_of(3)
    {
        return None;
    }
    if indices.iter().copied().fold(0u32, u32::max) >= vertex_count {
        return None;
    }
    try_build_pred_plan_neighbor_inner(indices, v_count).ok()
}

fn try_build_pred_plan_src<S: TriSource>(src: S, v_count: usize) -> Result<PredPlan, &'static str> {
    let ntris = src.ntris();
    if ntris == 1 {
        let mut cache = NoEdgeCache;
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else if ntris <= 5 {
        let mut buf = [EMPTY_SMALL_EDGE; 32];
        let mut cache = SmallEdgeCache { table: &mut buf };
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else if ntris <= 21 {
        let mut buf = [EMPTY_SMALL_EDGE; 128];
        let mut cache = SmallEdgeCache { table: &mut buf };
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else if ntris <= 42 {
        let mut buf = [EMPTY_SMALL_EDGE; 256];
        let mut cache = SmallEdgeCache { table: &mut buf };
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else if ntris <= 170 {
        let mut buf: Box<[SmallEdgeEntry; 1024]> = vec![EMPTY_SMALL_EDGE; 1024]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let mut cache = SmallEdgeCache { table: &mut buf };
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else if v_count <= 65_536 {
        let mut cache = CompactEdgeCache::new();
        build_pred_plan_with_cache(src, v_count, &mut cache)
    } else {
        let mut cache = FullEdgeCache::new();
        build_pred_plan_with_cache(src, v_count, &mut cache)
    }
}

fn try_build_pred_plan_inner(indices: &[u32], v_count: usize) -> Result<PredPlan, &'static str> {
    try_build_pred_plan_src(indices, v_count)
}

/// Build a full prediction plan when caller has already validated all indices `< vertex_count`.
#[allow(dead_code)]
pub(crate) fn build_pred_plan_bounded(indices: &[u32], vertex_count: u32) -> Option<PredPlan> {
    let v_count = vertex_count as usize;
    if v_count == 0 || v_count > MAX_ELEMS || indices.is_empty() || !indices.len().is_multiple_of(3)
    {
        return None;
    }
    try_build_pred_plan_inner(indices, v_count).ok()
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
    if indices.iter().copied().fold(0u32, u32::max) >= vertex_count {
        return None;
    }
    try_build_pred_plan_inner(indices, v_count).ok()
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

    fn make_grid_tris(w: u32, h: u32) -> Vec<u32> {
        let mut tris = Vec::with_capacity((w * h * 6) as usize);
        for y in 0..h {
            for x in 0..w {
                let i0 = y * (w + 1) + x;
                let i1 = i0 + 1;
                let i2 = i0 + (w + 1);
                let i3 = i2 + 1;
                tris.extend_from_slice(&[i0, i1, i2, i2, i1, i3]);
            }
        }
        tris
    }

    fn make_disconnected_cad_boxes(nboxes: u32) -> Vec<u32> {
        // Each box has 24 unique vertices (6 hard-edged faces x 4 verts) and 12 triangles.
        let mut tris = Vec::with_capacity((nboxes * 36) as usize);
        for b in 0..nboxes {
            let base = b * 24;
            for f in 0..6u32 {
                let v = base + f * 4;
                tris.extend_from_slice(&[v, v + 1, v + 2, v, v + 2, v + 3]);
            }
        }
        tris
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

        // u8 indices (triangles -> FIFO_HWM via legacy wrapper)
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
            0u32, 1, 2, 2, 1, 3, 100_000, 100_001, 100_002, 100_002, 100_001, 50, 100_000, 100_002,
            200_000,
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
        let w = 16u32;
        let h = 16u32;
        let mut tris = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i0 = y * (w + 1) + x;
                let i1 = i0 + 1;
                let i2 = i0 + (w + 1);
                let i3 = i2 + 1;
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
        assert!(p.len() < tris.len());
        let (dec_raw, dec_idx) = decode_indices(c, &p, COMP_U32, tris.len() as u32).unwrap();
        assert_eq!(dec_raw, raw);
        assert_eq!(dec_idx, tris);

        let mut bad = p.clone();
        bad.push(0);
        assert!(decode_indices(c, &bad, COMP_U32, tris.len() as u32).is_err());
    }

    #[test]
    fn fifo_non_hwm_two_rail_strip_v0_delta() {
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
        assert!(
            p.len() < 800,
            "unexpectedly large 2-rail strip: {} B",
            p.len()
        );
        let (dec_raw, dec_idx) = decode_indices(c, &p, COMP_U32, tris.len() as u32).unwrap();
        assert_eq!(dec_raw, raw);
        assert_eq!(dec_idx, tris);
    }

    #[test]
    fn meshlet_strip_regular_grid_ratio_and_exact_winding() {
        // 100x100 quad grid = 20,000 triangles, 10,201 vertices (raw u32 = 240,000 B).
        let tris = make_grid_tris(100, 100);
        let ntris = tris.len() / 3;
        let raw = pack_u32(&tris);

        let (codec, payload, emitted) = encode_indices_with_options(
            &raw,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(codec, IDX_MESHLET_STRIP);

        let bytes_per_tri = payload.len() as f64 / ntris as f64;
        assert!(
            bytes_per_tri <= 0.75,
            "meshlet grid ratio {bytes_per_tri:.3} B/tri ({} B / {ntris} tris) exceeded 0.75 B/tri",
            payload.len()
        );

        let (dec_raw, dec_idx) =
            decode_indices(codec, &payload, COMP_U32, tris.len() as u32).unwrap();
        assert_eq!(dec_idx, emitted);
        assert_eq!(dec_raw, pack_u32(&emitted));
        assert!(triangles_winding_equal(&tris, &dec_idx));

        // Flipping a single triangle's winding must be caught by triangles_winding_equal.
        let mut flipped = dec_idx.clone();
        flipped.swap(1, 2);
        assert!(!triangles_winding_equal(&tris, &flipped));

        // PredPlan built on encoder emitted order and decoded order must match identically
        // and stay strictly causal over all 10,201 vertices.
        let vcount = 101 * 101;
        let plan_enc = build_pred_plan(&emitted, vcount).unwrap();
        let plan_dec = build_pred_plan(&dec_idx, vcount).unwrap();
        assert_eq!(plan_enc, plan_dec);
        assert_eq!(plan_dec.ops.len(), vcount as usize);
        let mut seen = vec![false; vcount as usize];
        for op in &plan_dec.ops {
            let d = op.dst() as usize;
            assert!(!seen[d]);
            match op.kind() {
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
                _ => panic!("invalid pred kind"),
            }
            seen[d] = true;
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn meshlet_strip_cad_boxes_non_manifold_degenerate_and_sparse() {
        // 1. Disconnected CAD boxes (64 boxes = 768 tris, 1536 verts).
        let boxes = make_disconnected_cad_boxes(64);
        let raw_boxes = pack_u16(&boxes.iter().map(|&v| v as u16).collect::<Vec<_>>());
        let (c, p, em) = encode_indices_with_options(
            &raw_boxes,
            COMP_U16,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let (dec_raw, dec_idx) = decode_indices(c, &p, COMP_U16, boxes.len() as u32).unwrap();
        assert_eq!(dec_idx, em);
        assert_eq!(dec_raw.len(), raw_boxes.len());
        assert!(triangles_winding_equal(&boxes, &dec_idx));

        // 2. Non-manifold edges (3 fins sharing edge (0,1), same-orientation duplicate,
        //    plus duplicate identical triangle and degenerate triangles).
        let nm: Vec<u32> = vec![
            0, 1, 2, // fin 1
            1, 0, 3, // fin 2 (opposite)
            1, 0, 4, // fin 3 (non-manifold opposite)
            0, 1, 5, // fin 4 (non-manifold same orientation)
            0, 1, 2, // exact duplicate triangle
            6, 6, 7, // degenerate edge
            8, 8, 8, // degenerate point
            9, 10, 11, // isolated triangle
        ];
        let raw_nm = pack_u32(&nm);
        let (c, p, em) = encode_indices_with_options(
            &raw_nm,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let (_, dec_nm) = decode_indices(c, &p, COMP_U32, nm.len() as u32).unwrap();
        assert_eq!(dec_nm, em);
        assert!(triangles_winding_equal(&nm, &dec_nm));

        // 3. Large hub fan (300 triangles sharing vertex 0 -> exercises hub candidate cap & refill).
        let mut fan = Vec::with_capacity(300 * 3);
        for i in 0u32..300 {
            fan.extend_from_slice(&[0, 1 + i, 1 + ((i + 1) % 300)]);
        }
        let raw_fan = pack_u32(&fan);
        let (c, p, em) = encode_indices_with_options(
            &raw_fan,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let (_, dec_fan) = decode_indices(c, &p, COMP_U32, fan.len() as u32).unwrap();
        assert_eq!(dec_fan, em);
        assert!(triangles_winding_equal(&fan, &dec_fan));

        // 4. Sparse u32 vertex IDs up to u32::MAX (must not OOM or overflow).
        let sparse = vec![
            0u32,
            1_000_000,
            u32::MAX - 1,
            u32::MAX - 1,
            1_000_000,
            u32::MAX,
        ];
        let raw_sparse = pack_u32(&sparse);
        let (c, p, em) = encode_indices_with_options(
            &raw_sparse,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let (_, dec_sparse) = decode_indices(c, &p, COMP_U32, sparse.len() as u32).unwrap();
        assert_eq!(dec_sparse, em);
        assert!(triangles_winding_equal(&sparse, &dec_sparse));
        // Decoding > u16::MAX values as u16 must fail cleanly.
        assert!(decode_indices(c, &p, COMP_U16, sparse.len() as u32).is_err());

        // 5. Single triangle and empty non-indexed mesh.
        let single = vec![2u8, 0, 1];
        let (c, p, em) = encode_indices_with_options(
            &single,
            COMP_U8,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let (_, dec_single) = decode_indices(c, &p, COMP_U8, 3).unwrap();
        assert_eq!(dec_single, em);
        assert!(triangles_winding_equal(&[2, 0, 1], &dec_single));

        let (ce, pe, eme) = encode_indices_with_options(
            &[],
            0,
            DRAW_TRIANGLES,
            IndexMode::Auto,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(ce, IDX_EMPTY);
        assert!(pe.is_empty() && eme.is_empty());
    }

    #[test]
    fn auto_mode_picks_smallest_across_all_three_codecs() {
        let grid = make_grid_tris(32, 32);
        let raw = pack_u32(&grid);
        let recoil = RecoilConfig::auto();

        let (_, p_fifo, _) = encode_indices_with_options(
            &raw,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::FifoOnly,
            recoil,
        )
        .unwrap();
        let (_, p_mesh, _) = encode_indices_with_options(
            &raw,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            recoil,
        )
        .unwrap();
        let p_delta = encode_delta(&grid, recoil);
        let (c_auto, p_auto, em_auto) =
            encode_indices_with_options(&raw, COMP_U32, DRAW_TRIANGLES, IndexMode::Auto, recoil)
                .unwrap();

        let min_len = p_fifo.len().min(p_mesh.len()).min(p_delta.len());
        assert_eq!(p_auto.len(), min_len);
        let (_, dec_auto) = decode_indices(c_auto, &p_auto, COMP_U32, grid.len() as u32).unwrap();
        assert_eq!(dec_auto, em_auto);
        assert!(triangles_winding_equal(&grid, &dec_auto));

        // On a tiny 1-triangle mesh, Auto should pick IDX_DELTA (smallest header overhead).
        let tiny = pack_u16(&[0, 1, 2]);
        let (c_tiny, p_tiny, em_tiny) =
            encode_indices_with_options(&tiny, COMP_U16, DRAW_TRIANGLES, IndexMode::Auto, recoil)
                .unwrap();
        assert_eq!(c_tiny, IDX_DELTA);
        let (_, dec_tiny) = decode_indices(c_tiny, &p_tiny, COMP_U16, 3).unwrap();
        assert_eq!(dec_tiny, em_tiny);
        assert!(triangles_winding_equal(&[0, 1, 2], &dec_tiny));
    }

    #[test]
    fn meshlet_strip_shuffled_grid_beats_fifo_and_handles_recoil_splits() {
        // Take a 64x64 regular manifold grid (8,192 tris) and deterministically shuffle triangle
        // order: FIFO_HWM must preserve order, while IDX_MESHLET_STRIP recovers full locality.
        let orig = make_grid_tris(64, 64);
        let ntris = orig.len() / 3;
        let mut order: Vec<usize> = (0..ntris).collect();
        let mut state = 0x9E37_79B9u32;
        for i in (1..ntris).rev() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let j = (state as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut shuffled = Vec::with_capacity(orig.len());
        for t in order {
            shuffled.extend_from_slice(&orig[t * 3..t * 3 + 3]);
        }
        let raw = pack_u32(&shuffled);

        let (_, p_fifo, _) = encode_indices_with_options(
            &raw,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::FifoOnly,
            RecoilConfig::auto(),
        )
        .unwrap();

        for splits in [1u8, 4, 8, 16] {
            let (c, p_mesh, em) = encode_indices_with_options(
                &raw,
                COMP_U32,
                DRAW_TRIANGLES,
                IndexMode::Meshlets,
                RecoilConfig::splits(splits),
            )
            .unwrap();
            assert_eq!(c, IDX_MESHLET_STRIP);
            let bpt = p_mesh.len() as f64 / ntris as f64;
            assert!(
                bpt <= 0.75,
                "shuffled grid splits={splits}: {bpt:.3} B/tri exceeded 0.75 B/tri"
            );
            assert!(
                p_mesh.len() * 2 < p_fifo.len(),
                "meshlet ({} B) should beat FIFO ({} B) by >2x on shuffled grid",
                p_mesh.len(),
                p_fifo.len()
            );
            let (_, dec) = decode_indices(c, &p_mesh, COMP_U32, shuffled.len() as u32).unwrap();
            assert_eq!(dec, em);
            assert!(triangles_winding_equal(&orig, &dec));
            assert!(triangles_winding_equal(&shuffled, &dec));
        }

        // Auto must choose IDX_MESHLET_STRIP on the shuffled grid.
        let (c_auto, _, em_auto) = encode_indices_with_options(
            &raw,
            COMP_U32,
            DRAW_TRIANGLES,
            IndexMode::Auto,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c_auto, IDX_MESHLET_STRIP);
        assert!(triangles_winding_equal(&orig, &em_auto));
    }

    #[test]
    fn meshlet_rejects_corrupted_and_adversarial_bitstreams() {
        let grid = make_grid_tris(8, 8);
        let raw = pack_u16(&grid.iter().map(|&v| v as u16).collect::<Vec<_>>());
        let (c, valid, _) = encode_indices_with_options(
            &raw,
            COMP_U16,
            DRAW_TRIANGLES,
            IndexMode::Meshlets,
            RecoilConfig::auto(),
        )
        .unwrap();
        assert_eq!(c, IDX_MESHLET_STRIP);
        let count = grid.len() as u32;

        // Truncated at every prefix must fail without panicking.
        for cut in 0..valid.len() {
            assert!(
                decode_indices(IDX_MESHLET_STRIP, &valid[..cut], COMP_U16, count).is_err(),
                "truncated prefix len={cut} unexpectedly succeeded"
            );
        }

        // Trailing byte must fail.
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(decode_indices(IDX_MESHLET_STRIP, &trailing, COMP_U16, count).is_err());

        // Zero count or non-multiple-of-3 count must fail.
        assert!(decode_indices(IDX_MESHLET_STRIP, &valid, COMP_U16, 0).is_err());
        assert!(decode_indices(IDX_MESHLET_STRIP, &valid, COMP_U16, 4).is_err());

        // Crafted payload with num_meshlets == 0 or > ntris must fail.
        let mut zero_m = Vec::new();
        write_u32_le(&mut zero_m, 0);
        assert!(decode_indices(IDX_MESHLET_STRIP, &zero_m, COMP_U16, 3).is_err());

        let mut huge_m = Vec::new();
        write_u32_le(&mut huge_m, 99);
        assert!(decode_indices(IDX_MESHLET_STRIP, &huge_m, COMP_U16, 3).is_err());

        // Crafted 1-meshlet, 1-tri payload with invalid vc (> 3 * tc), invalid cmd (15),
        // non-restart first cmd (0), out-of-range local vertex, and u32 gap overflow.
        let build_crafted =
            |vc: u8, tc: u8, base: u32, gaps: &[u32], cmds: &[u8], deltas: &[u8]| {
                let mut p = Vec::new();
                write_u32_le(&mut p, 1); // 1 meshlet
                p.push(0); // raw hdr
                write_u32_le(&mut p, 2);
                p.push(vc);
                p.push(tc);
                encode_u32s_with_recoil(&[zigzag_i32(base as i32)], &mut p, RecoilConfig::auto());
                encode_u32s_with_recoil(gaps, &mut p, RecoilConfig::auto());
                p.push(0); // raw cmds
                write_u32_le(&mut p, cmds.len() as u32);
                p.extend_from_slice(cmds);
                write_u32_le(&mut p, deltas.len() as u32);
                if !deltas.is_empty() {
                    p.push(0); // raw deltas
                    write_u32_le(&mut p, deltas.len() as u32);
                    p.extend_from_slice(deltas);
                }
                p
            };

        // Valid baseline crafted 1-tri meshlet.
        let ok_p = build_crafted(3, 1, 0, &[0, 0], &[CMD_RESTART], &[0, 1, 2]);
        let (_, ok_idx) = decode_indices(IDX_MESHLET_STRIP, &ok_p, COMP_U16, 3).unwrap();
        assert_eq!(ok_idx, vec![0, 1, 2]);

        // vc > 3 * tc (4 > 3).
        let bad_vc = build_crafted(4, 1, 0, &[0, 0, 0], &[CMD_RESTART], &[0, 1, 2]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_vc, COMP_U16, 3).is_err());

        // vc > 64.
        let bad_vc65 = build_crafted(65, 30, 0, &[0; 64], &[CMD_RESTART; 30], &[0; 90]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_vc65, COMP_U16, 90).is_err());

        // First cmd is strip-extend (0) without prior restart.
        let bad_first = build_crafted(3, 1, 0, &[0, 0], &[0], &[]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_first, COMP_U16, 3).is_err());

        // Unknown command byte (15).
        let bad_cmd = build_crafted(3, 1, 0, &[0, 0], &[15], &[]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_cmd, COMP_U16, 3).is_err());

        // Out-of-range branch slot (6 when bhead == 0).
        let bad_branch = build_crafted(3, 1, 0, &[0, 0], &[6], &[0]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_branch, COMP_U16, 3).is_err());

        // Delta >= 64.
        let bad_delta = build_crafted(3, 1, 0, &[0, 0], &[CMD_RESTART], &[64, 0, 0]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_delta, COMP_U16, 3).is_err());

        // Local vertex index >= vc (a = 3 when vc = 3).
        let bad_vert = build_crafted(3, 1, 0, &[0, 0], &[CMD_RESTART], &[0, 1, 3]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_vert, COMP_U16, 3).is_err());

        // u32 gap overflow (base = u32::MAX, gap = 0 -> base + 1 overflows u32).
        let bad_ovf = build_crafted(2, 1, u32::MAX, &[0], &[CMD_RESTART], &[0, 1, 0]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_ovf, COMP_U32, 3).is_err());

        // Vertex index exceeds u8 max when decoding as COMP_U8.
        let bad_u8 = build_crafted(3, 1, 255, &[0, 0], &[CMD_RESTART], &[0, 1, 2]);
        assert!(decode_indices(IDX_MESHLET_STRIP, &bad_u8, COMP_U8, 3).is_err());
    }

    #[test]
    fn pred_plan_covers_all_kinds_and_causality() {
        assert_eq!(core::mem::size_of::<PredOp>(), 16);
        let indices = vec![0u32, 1, 2, 2, 1, 3, 5, 6, 7];
        let plan = build_pred_plan(&indices, 8).unwrap();
        assert_eq!(plan.ops.len(), 8);

        let mut seen = [false; 8];
        let mut kinds = [0u32; 4];
        for op in &plan.ops {
            let d = op.dst() as usize;
            assert!(!seen[d], "vertex {d} emitted twice");
            match op.kind() {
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
            kinds[op.kind() as usize] += 1;
            seen[d] = true;
        }
        assert!(seen.iter().all(|&s| s));
        assert!(kinds[0] >= 2);
        assert!(kinds[1] >= 1);
        assert!(kinds[2] >= 1);
        assert_eq!(kinds[3], 1);

        assert!(build_pred_plan(&[0, 1, 8], 8).is_none());
        assert!(build_pred_plan(&[0, 1], 8).is_none());
        assert!(build_pred_plan(&[], 8).is_none());
        assert!(build_pred_plan(&[0, 1, 2], 0).is_none());
        assert!(build_pred_plan_neighbor(&[0, 1, 8], 8).is_none());
        assert!(build_pred_plan_neighbor(&[0, 1], 8).is_none());
        assert!(build_pred_plan_neighbor(&[], 8).is_none());
        assert!(build_pred_plan_neighbor(&[0, 1, 2], 0).is_none());
    }

    #[test]
    fn pred_plan_neighbor_and_tiered_cache_exact_parity() {
        fn ref_build_pred_plan(indices: &[u32], vertex_count: u32) -> PredPlan {
            let v_count = vertex_count as usize;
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
                                if clo == lo
                                    && chi == hi
                                    && copp < vertex_count
                                    && seen[copp as usize]
                                {
                                    para = Some(copp);
                                }
                            }
                            if let Some(opp) = para {
                                PredOp::new(w, 3, u, v, opp)
                            } else {
                                PredOp::new(w, 2, u, v, 0)
                            }
                        } else if su {
                            PredOp::new(w, 1, u, 0, 0)
                        } else if sv {
                            PredOp::new(w, 1, v, 0, 0)
                        } else {
                            PredOp::new(w, 0, 0, 0, 0)
                        };
                        seen[w as usize] = true;
                        ops.push(op);
                    }
                }
                for (p, q, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                    if p != q && opp != p && opp != q {
                        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
                        edge_cache[edge_hash(lo, hi)] = (lo, hi, opp);
                    }
                }
            }
            for (v, &was_seen) in seen.iter().enumerate() {
                if !was_seen {
                    ops.push(PredOp::new(v as u32, 0, 0, 0, 0));
                }
            }
            PredPlan { ops }
        }

        let assert_plans = |indices: &[u32], vcount: u32| {
            let expected = ref_build_pred_plan(indices, vcount);
            let actual = build_pred_plan(indices, vcount).unwrap();
            assert_eq!(actual, expected);

            let nbr = build_pred_plan_neighbor(indices, vcount).unwrap();
            assert_eq!(nbr.ops.len(), expected.ops.len());
            for (n, e) in nbr.ops.iter().zip(expected.ops.iter()) {
                assert_eq!(n.dst(), e.dst());
                assert_eq!(n.has_neighbor(), e.has_neighbor());
                if e.has_neighbor() {
                    assert_eq!(n.a, e.a);
                }
            }
        };

        // Sweep every tiered edge_cache boundary (1, 2, 5, 6, 21, 22, 42, 43, 85, 170, 171, 300).
        let big_grid = make_grid_tris(20, 20); // 800 tris, 441 verts
        for ntris in [1usize, 2, 5, 6, 21, 22, 42, 43, 85, 170, 171, 300] {
            assert_plans(&big_grid[..ntris * 3], 441);
        }

        // Degenerate (a==b, a==c, b==c, a==b==c), duplicate, non-manifold, and unreferenced vertices.
        let tricky = vec![
            0, 1, 2, 2, 1, 3, 4, 4, 5, 6, 6, 6, 0, 1, 7, 7, 0, 8, 9, 10, 9, 11, 12, 12, 13, 1, 13,
        ];
        assert_plans(&tricky, 16);

        // Explicit 12-bit edge_hash collision inside the smallest (ntris <= 5) stack cache:
        // find a distinct edge (p, q) whose edge_hash(p, q) == edge_hash(0, 1).
        let target_h = edge_hash(0, 1);
        let mut coll = None;
        'outer: for p in 4u32..500 {
            for q in (p + 1)..500 {
                if edge_hash(p, q) == target_h {
                    coll = Some((p, q));
                    break 'outer;
                }
            }
        }
        let (cp, cq) = coll.expect("12-bit hash collision exists");
        let vcount = cq + 3;
        // Tri 0 inserts edge (0, 1) -> opp 2; Tri 1 inserts colliding (cp, cq) -> evicts (0, 1);
        // Tri 2 queries (0, 1) for new vertex 3 and must fall back to kind=2 (not kind=3).
        let coll_tris = vec![0, 1, 2, cp, cq, cq + 1, 1, 0, 3];
        assert_plans(&coll_tris, vcount);
    }

    #[test]
    fn decode_indices_with_u32_and_bounded_all_codecs_and_types() {
        let tris_u8 = vec![0u8, 1, 2, 2, 1, 3, 3, 1, 4, 4, 2, 0];
        let tris_u16: Vec<u16> = make_grid_tris(6, 6).into_iter().map(|v| v as u16).collect();
        let tris_u32 = make_grid_tris(8, 8);
        let recoil = RecoilConfig::auto();

        let cases: Vec<(u32, Vec<u8>, u32, u32)> = vec![
            (COMP_U8, tris_u8.clone(), tris_u8.len() as u32, 5),
            (COMP_U16, pack_u16(&tris_u16), tris_u16.len() as u32, 49),
            (COMP_U32, pack_u32(&tris_u32), tris_u32.len() as u32, 81),
        ];

        for (comp_type, raw, count, vcount) in cases {
            for mode in [IndexMode::FifoOnly, IndexMode::Meshlets] {
                let (codec, payload, emitted) =
                    encode_indices_with_options(&raw, comp_type, DRAW_TRIANGLES, mode, recoil)
                        .unwrap();
                let (r_full, idx_full) =
                    decode_indices_with_u32(codec, &payload, comp_type, count, true).unwrap();
                assert_eq!(idx_full, emitted);

                let (r_no, idx_no) =
                    decode_indices_with_u32(codec, &payload, comp_type, count, false).unwrap();
                assert_eq!(r_no, r_full);
                assert!(idx_no.is_empty());

                let (r_b, idx_b) =
                    decode_indices_bounded(codec, &payload, comp_type, count, vcount, false)
                        .unwrap();
                assert_eq!(r_b, r_full);
                assert!(idx_b.is_empty());

                assert!(decode_indices_bounded(
                    codec,
                    &payload,
                    comp_type,
                    count,
                    vcount - 1,
                    false
                )
                .is_err());
                assert!(
                    decode_indices_bounded(codec, &payload, comp_type, count, 0, true).is_err()
                );
            }

            // Also check IDX_DELTA via non-triangle draw mode (LINES = 1).
            let (codec, payload, emitted) =
                encode_indices_with_options(&raw, comp_type, 1, IndexMode::Auto, recoil).unwrap();
            assert_eq!(codec, IDX_DELTA);
            let (r_full, idx_full) =
                decode_indices_bounded(codec, &payload, comp_type, count, vcount, true).unwrap();
            assert_eq!(r_full, raw);
            assert_eq!(idx_full, emitted);
            let (r_no, idx_no) =
                decode_indices_bounded(codec, &payload, comp_type, count, vcount, false).unwrap();
            assert_eq!(r_no, raw);
            assert!(idx_no.is_empty());
            assert!(
                decode_indices_bounded(codec, &payload, comp_type, count, vcount - 1, false)
                    .is_err()
            );
            assert!(decode_indices_bounded(codec, &payload, comp_type, count, 0, false).is_err());
        }

        // IDX_EMPTY with vertex_count = 0 must succeed.
        let (re, ie) = decode_indices_bounded(IDX_EMPTY, &[], 0, 0, 0, false).unwrap();
        assert!(re.is_empty() && ie.is_empty());
    }

    #[test]
    fn fifo_lut_and_ring_search_parity() {
        for (cmd, &(e, rot, v2_kind)) in FIFO_CMD_LUT.iter().enumerate() {
            let t = cmd >> 2;
            assert_eq!(e as usize, t / 3);
            assert_eq!(rot as usize, t % 3);
            assert_eq!(v2_kind as usize, cmd & 3);
        }

        let mut vert_fifo = [0u32; 16];
        let mut edge_fifo = [0u64; 16];
        for head in 0usize..40 {
            if head > 0 {
                let v = ((head * 5) % 11) as u32;
                vert_fifo[(head - 1) & 15] = v;
                edge_fifo[(head - 1) & 15] = pack_edge_u64(v, (v + 1) % 11);
            }
            let filled = head.min(16);
            for probe in 0u32..12 {
                let expected_v = (0..filled)
                    .find(|&s| vert_fifo[(head - 1 - s) & 15] == probe)
                    .map(|s| s as u8);
                assert_eq!(find_in_vert_fifo(&vert_fifo, head, probe), expected_v);

                let (a, b, c) = (probe, (probe + 1) % 11, (probe + 2) % 11);
                let e_ba = pack_edge_u64(b, a);
                let e_cb = pack_edge_u64(c, b);
                let e_ac = pack_edge_u64(a, c);
                let mut expected_e = None;
                for e in 0..filled {
                    let edge = edge_fifo[(head - 1 - e) & 15];
                    if edge == e_ba {
                        expected_e = Some((e, 0u8));
                        break;
                    }
                    if edge == e_cb {
                        expected_e = Some((e, 1u8));
                        break;
                    }
                    if edge == e_ac {
                        expected_e = Some((e, 2u8));
                        break;
                    }
                }
                assert_eq!(
                    find_in_edge_fifo(&edge_fifo, head, e_ba, e_cb, e_ac),
                    expected_e
                );
            }
        }
    }

    #[test]
    fn fused_prepare_and_finish_bit_identical_all_codecs_and_modes() {
        let assert_fused_parity =
            |codec: u8, payload: &[u8], comp_type: u32, count: u32, vcount: u32| {
                let (exp_raw, exp_idx) =
                    decode_indices_bounded(codec, payload, comp_type, count, vcount, true).unwrap();
                let exp_full = build_pred_plan_bounded(&exp_idx, vcount);
                let exp_nbr = build_pred_plan_neighbor_bounded(&exp_idx, vcount);

                for allow_par in [false, true] {
                    for (mode, exp_plan) in [
                        (IndexPlanMode::None, &None),
                        (IndexPlanMode::Neighbor, &exp_nbr),
                        (IndexPlanMode::Full, &exp_full),
                    ] {
                        let prep = prepare_indices_decode_with_par(
                            codec, payload, comp_type, count, allow_par,
                        )
                        .unwrap();
                        let (got_raw, got_plan) =
                            finish_indices_with_plan(prep, vcount, mode).unwrap();
                        assert_eq!(got_raw, exp_raw);
                        assert_eq!(&got_plan, exp_plan);
                    }
                }
            };

        let recoil = RecoilConfig::auto();

        // 1. IDX_EMPTY across all modes and vertex counts (0 and non-zero).
        for vc in [0u32, 1, 16] {
            assert_fused_parity(IDX_EMPTY, &[], 0, 0, vc);
        }

        // 2. u8 / u16 / u32 across IDX_FIFO_HWM, IDX_MESHLET_STRIP, and IDX_DELTA (triangles),
        //    both exact vertex_count and extra unvisited vertices.
        let tris_u8 = vec![0u8, 1, 2, 2, 1, 3, 3, 1, 4, 4, 2, 0];
        let tris_u16: Vec<u16> = make_grid_tris(14, 14)
            .into_iter()
            .map(|v| v as u16)
            .collect();
        let tris_u32 = make_grid_tris(16, 16);

        let typed_cases: Vec<(u32, Vec<u8>, u32, u32)> = vec![
            (COMP_U8, tris_u8.clone(), tris_u8.len() as u32, 5),
            (
                COMP_U16,
                pack_u16(&tris_u16),
                tris_u16.len() as u32,
                15 * 15,
            ),
            (
                COMP_U32,
                pack_u32(&tris_u32),
                tris_u32.len() as u32,
                17 * 17,
            ),
        ];

        for (comp_type, raw, count, min_vc) in typed_cases {
            for idx_mode in [IndexMode::FifoOnly, IndexMode::Meshlets] {
                let (codec, payload, _) =
                    encode_indices_with_options(&raw, comp_type, DRAW_TRIANGLES, idx_mode, recoil)
                        .unwrap();
                // Exact vertex_count (hits early-complete path) and padded vertex_count (hits trailing unvisited sweep).
                assert_fused_parity(codec, &payload, comp_type, count, min_vc);
                assert_fused_parity(codec, &payload, comp_type, count, min_vc + 19);

                // Out-of-bounds vertex_count and vertex_count == 0 must fail identically.
                for mode in [
                    IndexPlanMode::None,
                    IndexPlanMode::Neighbor,
                    IndexPlanMode::Full,
                ] {
                    let prep_oob =
                        prepare_indices_decode_with_par(codec, &payload, comp_type, count, false)
                            .unwrap();
                    assert_eq!(
                        finish_indices_with_plan(prep_oob, min_vc - 1, mode).unwrap_err(),
                        "idx range"
                    );
                    let prep_zero =
                        prepare_indices_decode_with_par(codec, &payload, comp_type, count, false)
                            .unwrap();
                    assert_eq!(
                        finish_indices_with_plan(prep_zero, 0, mode).unwrap_err(),
                        "idx range"
                    );
                }

                // Trailing byte rejected in Phase 1.
                let mut trailing = payload.clone();
                trailing.push(0);
                assert!(
                    prepare_indices_decode_with_par(codec, &trailing, comp_type, count, false)
                        .is_err()
                );
            }

            // IDX_DELTA encoding triangle buffers (draw_mode = 1 forces IDX_DELTA on multiple-of-3 counts).
            let (codec, payload, _) =
                encode_indices_with_options(&raw, comp_type, 1, IndexMode::Auto, recoil).unwrap();
            assert_eq!(codec, IDX_DELTA);
            assert_fused_parity(codec, &payload, comp_type, count, min_vc);
            assert_fused_parity(codec, &payload, comp_type, count, min_vc + 13);

            for mode in [
                IndexPlanMode::None,
                IndexPlanMode::Neighbor,
                IndexPlanMode::Full,
            ] {
                let prep_oob =
                    prepare_indices_decode_with_par(codec, &payload, comp_type, count, false)
                        .unwrap();
                assert_eq!(
                    finish_indices_with_plan(prep_oob, min_vc - 1, mode).unwrap_err(),
                    "idx range"
                );
            }
        }

        // 3. Non-multiple-of-3 and empty IDX_DELTA must skip PredPlan cleanly (None).
        let lines = vec![0u16, 1, 1, 2, 2, 7, 7, 3];
        let raw_lines = pack_u16(&lines);
        let (c_lines, p_lines, _) =
            encode_indices_with_options(&raw_lines, COMP_U16, 1, IndexMode::Auto, recoil).unwrap();
        assert_eq!(c_lines, IDX_DELTA);
        assert_fused_parity(c_lines, &p_lines, COMP_U16, lines.len() as u32, 10);

        let (c_zero, p_zero, _) =
            encode_indices_with_options(&[], COMP_U16, 1, IndexMode::Auto, recoil).unwrap();
        assert_eq!(c_zero, IDX_DELTA);
        assert_fused_parity(c_zero, &p_zero, COMP_U16, 0, 0);
        assert_fused_parity(c_zero, &p_zero, COMP_U16, 0, 8);

        // 4. Degenerate triangles (a==b, a==c, b==c, a==b==c), duplicates, non-manifold edges,
        //    and unvisited vertex gaps across all 3 codecs.
        let tricky: Vec<u32> = vec![
            0, 1, 2, 2, 1, 3, 4, 4, 5, 6, 6, 6, 0, 1, 7, 7, 0, 8, 9, 10, 9, 11, 12, 12, 15, 1, 15,
        ];
        let raw_tricky = pack_u32(&tricky);
        for (draw_mode, idx_mode) in [
            (DRAW_TRIANGLES, IndexMode::FifoOnly),
            (DRAW_TRIANGLES, IndexMode::Meshlets),
            (1, IndexMode::Auto),
        ] {
            let (codec, payload, _) =
                encode_indices_with_options(&raw_tricky, COMP_U32, draw_mode, idx_mode, recoil)
                    .unwrap();
            // Vertices 13, 14, 16..20 are unvisited.
            assert_fused_parity(codec, &payload, COMP_U32, tricky.len() as u32, 20);
        }

        // 5. Tiered edge-cache boundary sweep (1..=300 tris) + explicit 12-bit hash collision.
        let big_grid = make_grid_tris(20, 20); // 800 tris, 441 verts
        for ntris in [1usize, 2, 5, 6, 21, 22, 42, 43, 85, 170, 171, 300] {
            let slice = &big_grid[..ntris * 3];
            let raw = pack_u32(slice);
            for (draw_mode, idx_mode) in [
                (DRAW_TRIANGLES, IndexMode::FifoOnly),
                (DRAW_TRIANGLES, IndexMode::Meshlets),
                (1, IndexMode::Auto),
            ] {
                let (codec, payload, _) =
                    encode_indices_with_options(&raw, COMP_U32, draw_mode, idx_mode, recoil)
                        .unwrap();
                assert_fused_parity(codec, &payload, COMP_U32, slice.len() as u32, 441);
            }
        }

        let target_h = edge_hash(0, 1);
        let mut coll = None;
        'outer: for p in 4u32..500 {
            for q in (p + 1)..500 {
                if edge_hash(p, q) == target_h {
                    coll = Some((p, q));
                    break 'outer;
                }
            }
        }
        let (cp, cq) = coll.expect("12-bit hash collision exists");
        let coll_tris = vec![0u32, 1, 2, cp, cq, cq + 1, 1, 0, 3];
        let raw_coll = pack_u32(&coll_tris);
        for (draw_mode, idx_mode) in [
            (DRAW_TRIANGLES, IndexMode::FifoOnly),
            (DRAW_TRIANGLES, IndexMode::Meshlets),
            (1, IndexMode::Auto),
        ] {
            let (codec, payload, _) =
                encode_indices_with_options(&raw_coll, COMP_U32, draw_mode, idx_mode, recoil)
                    .unwrap();
            assert_fused_parity(codec, &payload, COMP_U32, coll_tris.len() as u32, cq + 3);
        }

        // 6. vertex_count > MAX_ELEMS skips PredPlan cleanly (returns None, matching build_pred_plan_bounded).
        let tiny = vec![0u8, 1, 2];
        let (c_tiny, p_tiny, _) = encode_indices_with_options(
            &tiny,
            COMP_U8,
            DRAW_TRIANGLES,
            IndexMode::FifoOnly,
            recoil,
        )
        .unwrap();
        let prep = prepare_indices_decode_with_par(c_tiny, &p_tiny, COMP_U8, 3, false).unwrap();
        let (got_raw, got_plan) =
            finish_indices_with_plan(prep, (MAX_ELEMS as u32) + 1, IndexPlanMode::Full).unwrap();
        assert_eq!(got_raw, tiny);
        assert!(got_plan.is_none());
    }

    #[test]
    fn compact_edge_cache_and_raw_tris_match_full_edge_cache() {
        // Build a 16x16 grid (256 verts, 512 tris > 170 threshold so CompactEdgeCache runs)
        // plus disconnected quads (triggers cmd == 192 fast path in FIFO_HWM).
        let mut tris = Vec::new();
        for r in 0..15u32 {
            for c in 0..15u32 {
                let a = r * 16 + c;
                let b = a + 1;
                let d = a + 16;
                let e = d + 1;
                tris.extend_from_slice(&[a, b, e, a, e, d]);
            }
        }
        // Add 30 disconnected quads with fresh sequential vertices (cmd == 192 + edge reuse).
        let mut base = 256u32;
        for _ in 0..30 {
            tris.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            base += 4;
        }
        let v_count = base as usize;

        let mut compact = CompactEdgeCache::new();
        let mut full = FullEdgeCache::new();
        let plan_compact = build_pred_plan_with_cache(tris.as_slice(), v_count, &mut compact)
            .expect("compact plan");
        let plan_full =
            build_pred_plan_with_cache(tris.as_slice(), v_count, &mut full).expect("full plan");
        assert_eq!(plan_compact, plan_full);

        // Verify RawU16Tris and RawU32Tris produce bit-exact plans vs &[u32].
        let raw_u16 = pack_u16(&tris.iter().map(|&v| v as u16).collect::<Vec<_>>());
        let raw_u32 = pack_u32(&tris);
        assert_eq!(
            try_build_pred_plan_src(RawU16Tris(&raw_u16), v_count).unwrap(),
            plan_full
        );
        assert_eq!(
            try_build_pred_plan_src(RawU32Tris(&raw_u32), v_count).unwrap(),
            plan_full
        );
        assert_eq!(
            try_build_pred_plan_neighbor_src(RawU16Tris(&raw_u16), v_count).unwrap(),
            try_build_pred_plan_neighbor_inner(&tris, v_count).unwrap()
        );

        // Verify FIFO_HWM cmd==192 boundary when max_val < 2 (degenerate 2-vertex mesh).
        let degen = vec![0u8, 1, 0];
        let (codec, payload, _) = encode_indices_with_options(
            &degen,
            COMP_U8,
            DRAW_TRIANGLES,
            IndexMode::FifoOnly,
            RecoilConfig::auto(),
        )
        .unwrap();
        let (dec_raw, _) = decode_indices_bounded(codec, &payload, COMP_U8, 3, 2, false).unwrap();
        assert_eq!(dec_raw, degen);
    }
}
