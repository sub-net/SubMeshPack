//! SMP4 attribute codecs: selectable 12..=16-bit SoA fixed-point quantization
//! with crack-free global-grid support, adaptive parallelogram vs delta
//! prediction, reversible channel decorrelation, quantized tuple palette with
//! neighbor/MTF-FIFO coding, selectable 8/10-bit precise octahedral unit
//! normals, and lossless integer attributes.
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::glb::{comp_type_size, f32s, AttrStream};
use crate::index_codec::PredPlan;
use crate::int_codec::{
    decode_u16s_at, decode_u32s_at, encode_u16s_with_recoil, encode_u32s_with_recoil, read_u16_le,
    read_u32_le, unzigzag_u32, write_u16_le, write_u32_le, zigzag_i32, MAX_ELEMS,
};
use crate::rans::{decode_rans_recoil, encode_rans_recoil, RecoilConfig};
use alloc::vec;
use alloc::vec::Vec;

pub const ATTR_EMPTY: u8 = 0;
pub const ATTR_QUANT16_PARALLELOGRAM: u8 = 1;
pub const ATTR_QUANT16_DELTA: u8 = 2;
pub const ATTR_OCT_NORMAL: u8 = 3;
pub const ATTR_INT_DELTA: u8 = 4;
pub const ATTR_INT_RAW: u8 = 5;
pub const ATTR_QUANT16_PARA_DECORR: u8 = 6;
pub const ATTR_QUANT16_DELTA_DECORR: u8 = 7;
pub const ATTR_QUANT16_PALETTE: u8 = 8;

const MIN_QUANT_BITS: u8 = 12;
const MAX_QUANT_BITS: u8 = 16;
const MAX_PALETTE: usize = 16384;

const OCT_PRED_DELTA: u8 = 0;
const OCT_PRED_NEIGHBOR: u8 = 1;
const OCT_PRED_PARALLELOGRAM: u8 = 2;

/// Octahedral normal quantization precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NormalPrecision {
    /// 2x8-bit octahedral coordinates (`q in [-127, 127]`, `<= 0.75°` max error).
    Bits8,
    /// 2x10-bit octahedral coordinates (`q in [-511, 511]`, `<= 0.20°` max error).
    #[default]
    Bits10,
}

impl NormalPrecision {
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bits8 => 8,
            Self::Bits10 => 10,
        }
    }

    pub const fn from_bits(bits: u8) -> Result<Self, &'static str> {
        match bits {
            8 => Ok(Self::Bits8),
            10 => Ok(Self::Bits10),
            _ => Err("normal bits"),
        }
    }
}

/// Shared scene-wide bounding box for crack-free global-grid `POSITION`
/// quantization across multiple primitives or meshlets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalGridAabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Per-attribute encoding options for SMP4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttrEncodeOptions {
    pub pos_bits: u8,
    pub normal_precision: NormalPrecision,
    pub global_grid: Option<GlobalGridAabb>,
    pub recoil: RecoilConfig,
}

impl Default for AttrEncodeOptions {
    fn default() -> Self {
        Self {
            pos_bits: 16,
            normal_precision: NormalPrecision::Bits10,
            global_grid: None,
            recoil: RecoilConfig::auto(),
        }
    }
}

/// Encode an attribute stream with default SMP4 options (`pos_bits = 16`, `oct10`, local AABB).
pub fn encode_attr(
    attr: &AttrStream,
    pred_plan: Option<&PredPlan>,
) -> Result<(u8, Vec<u8>), &'static str> {
    encode_attr_with_options(attr, pred_plan, &AttrEncodeOptions::default())
}

/// Encode an attribute stream with explicit SMP4 quantization, normal precision,
/// optional crack-free global grid AABB, and Recoil rANS configuration.
pub fn encode_attr_with_options(
    attr: &AttrStream,
    pred_plan: Option<&PredPlan>,
    opts: &AttrEncodeOptions,
) -> Result<(u8, Vec<u8>), &'static str> {
    if !(MIN_QUANT_BITS..=MAX_QUANT_BITS).contains(&opts.pos_bits) {
        return Err("pos bits");
    }
    if let Some(aabb) = opts.global_grid {
        for c in 0..3 {
            if !aabb.min[c].is_finite() || !aabb.max[c].is_finite() {
                return Err("non-finite bounds");
            }
            if aabb.min[c] > aabb.max[c] {
                return Err("invalid bounds");
            }
        }
    }
    if attr.ncomp == 0 || attr.ncomp > 4 {
        return Err("ncomp");
    }
    let csize = comp_type_size(attr.comp_type)?;
    let ncomp = attr.ncomp as usize;
    let count = attr.count as usize;
    let total_elems = count.checked_mul(ncomp).ok_or("attr overflow")?;
    if total_elems > MAX_ELEMS {
        return Err("attr overflow");
    }
    let expect_bytes = total_elems.checked_mul(csize).ok_or("attr overflow")?;
    if attr.bytes.len() != expect_bytes {
        return Err("attr bytes");
    }
    if count == 0 {
        return Ok((ATTR_EMPTY, Vec::new()));
    }
    if let Some(plan) = pred_plan {
        if plan.ops.len() != count {
            return Err("pred plan len");
        }
    }

    if attr.comp_type == 5126 {
        let vals = f32s(&attr.bytes)?;
        for &v in &vals {
            if !v.is_finite() {
                return Err("non-finite attr");
            }
        }
        if attr.name == "NORMAL" && ncomp == 3 && all_unit_normals(&vals, count) {
            return Ok((
                ATTR_OCT_NORMAL,
                encode_oct_normal(
                    &vals,
                    count,
                    opts.normal_precision.bits(),
                    pred_plan,
                    opts.recoil,
                ),
            ));
        }
        let quant_bits = if attr.name == "POSITION" {
            opts.pos_bits
        } else {
            MAX_QUANT_BITS
        };
        let fixed_bounds = if attr.name == "POSITION" && ncomp == 3 {
            opts.global_grid
        } else {
            None
        };
        return Ok(encode_best_quant(
            &vals,
            ncomp,
            count,
            quant_bits,
            fixed_bounds,
            pred_plan,
            opts.recoil,
        ));
    }

    // Lossless integer attributes (5120..=5125).
    let delta = encode_int_delta(
        &attr.bytes,
        attr.comp_type,
        ncomp,
        count,
        pred_plan,
        opts.recoil,
    )?;
    let raw = encode_int_raw(&attr.bytes, opts.recoil);
    if raw.len() < delta.len() {
        Ok((ATTR_INT_RAW, raw))
    } else {
        Ok((ATTR_INT_DELTA, delta))
    }
}

pub fn decode_attr(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    ncomp: u8,
    count: u32,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    if ncomp == 0 || ncomp > 4 {
        return Err("ncomp");
    }
    let csize = comp_type_size(comp_type)?;
    let ncomp_u = ncomp as usize;
    let count_u = count as usize;
    let total_elems = count_u.checked_mul(ncomp_u).ok_or("attr overflow")?;
    if total_elems > MAX_ELEMS {
        return Err("attr overflow");
    }
    let _expect_bytes = total_elems.checked_mul(csize).ok_or("attr overflow")?;

    match codec {
        ATTR_EMPTY => {
            if count_u != 0 || !payload.is_empty() {
                return Err("attr empty");
            }
            Ok(Vec::new())
        }
        ATTR_QUANT16_PARALLELOGRAM => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            let plan = pred_plan.ok_or("no pred plan")?;
            if plan.ops.len() != count_u {
                return Err("pred plan len");
            }
            decode_quant_channels(payload, ncomp_u, count_u, Some(plan), false)
        }
        ATTR_QUANT16_DELTA => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant_channels(payload, ncomp_u, count_u, None, false)
        }
        ATTR_QUANT16_PARA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            let plan = pred_plan.ok_or("no pred plan")?;
            if plan.ops.len() != count_u {
                return Err("pred plan len");
            }
            decode_quant_channels(payload, ncomp_u, count_u, Some(plan), true)
        }
        ATTR_QUANT16_DELTA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant_channels(payload, ncomp_u, count_u, None, true)
        }
        ATTR_QUANT16_PALETTE => {
            if comp_type != 5126 || ncomp_u < 2 || count_u == 0 {
                return Err("attr codec");
            }
            if let Some(plan) = pred_plan {
                if plan.ops.len() != count_u {
                    return Err("pred plan len");
                }
            }
            decode_quant_palette(payload, ncomp_u, count_u, pred_plan)
        }
        ATTR_OCT_NORMAL => {
            if comp_type != 5126 || ncomp_u != 3 || count_u == 0 {
                return Err("attr codec");
            }
            if let Some(plan) = pred_plan {
                if plan.ops.len() != count_u {
                    return Err("pred plan len");
                }
            }
            decode_oct_normal(payload, count_u, pred_plan)
        }
        ATTR_INT_DELTA => {
            if comp_type == 5126 || count_u == 0 {
                return Err("attr codec");
            }
            if let Some(plan) = pred_plan {
                if plan.ops.len() != count_u {
                    return Err("pred plan len");
                }
            }
            decode_int_delta(payload, comp_type, ncomp_u, count_u, pred_plan)
        }
        ATTR_INT_RAW => {
            if comp_type == 5126 || count_u == 0 {
                return Err("attr codec");
            }
            decode_int_raw(payload, total_elems * csize)
        }
        _ => Err("attr codec"),
    }
}

fn all_unit_normals(vals: &[f32], count: usize) -> bool {
    for i in 0..count {
        let nx = vals[i * 3];
        let ny = vals[i * 3 + 1];
        let nz = vals[i * 3 + 2];
        let len2 = nx * nx + ny * ny + nz * nz;
        if !(0.9604..=1.0404).contains(&len2) {
            return false;
        }
    }
    true
}

fn channel_bounds(vals: &[f32], ncomp: usize, count: usize) -> ([f32; 4], [f32; 4]) {
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    for c in 0..ncomp {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for i in 0..count {
            let v = vals[i * ncomp + c];
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        mins[c] = mn;
        maxs[c] = mx;
    }
    (mins, maxs)
}

#[inline]
fn quant_max(quant_bits: u8) -> u32 {
    (1u32 << quant_bits) - 1
}

#[inline]
fn quantize_u16_bits(v: f32, mn: f32, mx: f32, qmax: u32) -> u16 {
    let span = (mx as f64) - (mn as f64);
    if span <= 0.0 || !span.is_finite() {
        return 0;
    }
    let qmax_f = qmax as f64;
    let t = (((v as f64) - (mn as f64)) / span) * qmax_f;
    if !t.is_finite() || t <= 0.0 {
        return 0;
    }
    if t >= qmax_f {
        return qmax as u16;
    }
    (t + 0.5) as u16
}

#[inline]
fn wrap_diff_bits(cur: u16, pred: u16, quant_bits: u8) -> u16 {
    let modulus = 1i32 << quant_bits;
    let mask = (modulus - 1) as u16;
    let half = modulus >> 1;
    let raw = cur.wrapping_sub(pred) & mask;
    let d = if (raw as i32) >= half {
        (raw as i32) - modulus
    } else {
        raw as i32
    };
    zigzag_i32(d) as u16
}

#[inline]
fn unwrap_add_bits(pred: u16, z: u16, quant_bits: u8) -> Result<u16, &'static str> {
    let qmax = quant_max(quant_bits);
    if u32::from(z) > qmax {
        return Err("quant range");
    }
    let mask = qmax as u16;
    let d = unzigzag_u32(u32::from(z));
    Ok(pred.wrapping_add(d as u16) & mask)
}

fn quantize_soa(
    vals: &[f32],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
) -> [Vec<u16>; 4] {
    let qmax = quant_max(quant_bits);
    let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for c in 0..ncomp {
        let mn = mins[c];
        let mx = maxs[c];
        let mut q = Vec::with_capacity(count);
        for i in 0..count {
            q.push(quantize_u16_bits(vals[i * ncomp + c], mn, mx, qmax));
        }
        chans[c] = q;
    }
    chans
}

fn decorrelate_rgb(chans: &[Vec<u16>; 4], ncomp: usize, count: usize, mask: u16) -> [Vec<u16>; 4] {
    let mut out: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    out[0] = chans[0].clone();
    let mut c1 = Vec::with_capacity(count);
    let mut c2 = Vec::with_capacity(count);
    for v in 0..count {
        let r = chans[0][v];
        c1.push(chans[1][v].wrapping_sub(r) & mask);
        c2.push(chans[2][v].wrapping_sub(r) & mask);
    }
    out[1] = c1;
    out[2] = c2;
    if ncomp == 4 {
        out[3] = chans[3].clone();
    }
    out
}

fn encode_best_quant(
    vals: &[f32],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
    fixed_bounds: Option<GlobalGridAabb>,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> (u8, Vec<u8>) {
    let (mins, maxs) = if let Some(aabb) = fixed_bounds {
        (
            [aabb.min[0], aabb.min[1], aabb.min[2], 0.0],
            [aabb.max[0], aabb.max[1], aabb.max[2], 0.0],
        )
    } else {
        channel_bounds(vals, ncomp, count)
    };
    let chans = quantize_soa(vals, &mins, &maxs, ncomp, count, quant_bits);
    let mask = quant_max(quant_bits) as u16;

    // Always evaluate sequential delta, and when a PredPlan is available also
    // evaluate parallelogram prediction and pick the smaller byte stream.
    let mut best_tag = ATTR_QUANT16_DELTA;
    let mut best_payload = encode_quant_channels(
        &chans, &mins, &maxs, ncomp, count, quant_bits, None, recoil,
    );

    if let Some(plan) = pred_plan {
        let cand = encode_quant_channels(
            &chans,
            &mins,
            &maxs,
            ncomp,
            count,
            quant_bits,
            Some(plan),
            recoil,
        );
        if cand.len() < best_payload.len() {
            best_tag = ATTR_QUANT16_PARALLELOGRAM;
            best_payload = cand;
        }
    }

    if ncomp >= 3 {
        let dec = decorrelate_rgb(&chans, ncomp, count, mask);
        let cand_delta = encode_quant_channels(
            &dec, &mins, &maxs, ncomp, count, quant_bits, None, recoil,
        );
        if cand_delta.len() < best_payload.len() {
            best_tag = ATTR_QUANT16_DELTA_DECORR;
            best_payload = cand_delta;
        }
        if let Some(plan) = pred_plan {
            let cand_para = encode_quant_channels(
                &dec,
                &mins,
                &maxs,
                ncomp,
                count,
                quant_bits,
                Some(plan),
                recoil,
            );
            if cand_para.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_PARA_DECORR;
                best_payload = cand_para;
            }
        }
    }

    if count >= 64 && ncomp >= 2 {
        if let Some(cand) = encode_quant_palette(
            &chans, &mins, &maxs, ncomp, count, quant_bits, pred_plan, recoil,
        ) {
            if cand.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_PALETTE;
                best_payload = cand;
            }
        }
    }

    (best_tag, best_payload)
}

#[allow(clippy::too_many_arguments)]
fn encode_quant_channels(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
    plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> Vec<u8> {
    let qmax = quant_max(quant_bits) as i32;
    let mut out = Vec::with_capacity(1 + ncomp * 8 + count * ncomp);
    out.push(quant_bits);
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    let mut zz = Vec::with_capacity(count);
    for q in chans.iter().take(ncomp) {
        zz.clear();
        if let Some(plan) = plan {
            let mut last = 0u16;
            for op in &plan.ops {
                let pred = match op.kind {
                    3 => (q[op.a as usize] as i32 + q[op.b as usize] as i32
                        - q[op.c as usize] as i32)
                        .clamp(0, qmax) as u16,
                    2 => ((q[op.a as usize] as u32 + q[op.b as usize] as u32) >> 1) as u16,
                    1 => q[op.a as usize],
                    _ => last,
                };
                let cur = q[op.dst as usize];
                zz.push(wrap_diff_bits(cur, pred, quant_bits));
                last = cur;
            }
        } else {
            let mut prev = 0u16;
            for &cur in q {
                zz.push(wrap_diff_bits(cur, prev, quant_bits));
                prev = cur;
            }
        }
        encode_u16s_with_recoil(&zz, &mut out, recoil);
    }
    out
}

fn decode_quant_channels(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    plan: Option<&PredPlan>,
    decorr: bool,
) -> Result<Vec<u8>, &'static str> {
    let hdr = read_quant_header(payload, ncomp)?;
    let quant_bits = hdr.quant_bits;
    let mut i = hdr.offset;
    let qmax = quant_max(quant_bits) as i32;
    let mask = qmax as u16;
    let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for ch in chans.iter_mut().take(ncomp) {
        let zz = decode_u16s_at(payload, &mut i, count)?;
        if let Some(plan) = plan {
            let mut q = vec![0u16; count];
            let mut last = 0u16;
            for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                let pred = match op.kind {
                    3 => (q[op.a as usize] as i32 + q[op.b as usize] as i32
                        - q[op.c as usize] as i32)
                        .clamp(0, qmax) as u16,
                    2 => ((q[op.a as usize] as u32 + q[op.b as usize] as u32) >> 1) as u16,
                    1 => q[op.a as usize],
                    _ => last,
                };
                let cur = unwrap_add_bits(pred, z, quant_bits)?;
                q[op.dst as usize] = cur;
                last = cur;
            }
            *ch = q;
        } else {
            let mut q = Vec::with_capacity(count);
            let mut prev = 0u16;
            for &z in &zz {
                let cur = unwrap_add_bits(prev, z, quant_bits)?;
                q.push(cur);
                prev = cur;
            }
            *ch = q;
        }
    }
    if i != payload.len() {
        return Err("attr trailing");
    }
    if decorr {
        for v in 0..count {
            let r = chans[0][v];
            chans[1][v] = chans[1][v].wrapping_add(r) & mask;
            chans[2][v] = chans[2][v].wrapping_add(r) & mask;
        }
    }
    Ok(dequantize_interleave(
        &chans, &hdr.mins, &hdr.maxs, ncomp, count, quant_bits,
    ))
}

#[inline]
fn pack_tuple_sort_key(chans: &[Vec<u16>; 4], ncomp: usize, v: usize) -> u64 {
    let q0 = chans[0][v] as u64;
    let q1 = chans[1][v] as u64;
    let q2 = if ncomp >= 3 { chans[2][v] as u64 } else { 0 };
    let q3 = if ncomp >= 4 { chans[3][v] as u64 } else { 0 };
    (q0 << 48) | (q1 << 32) | (q2 << 16) | q3
}

fn encode_palette_chans(
    pal_chans: &[Vec<u16>; 4],
    ncomp: usize,
    pal_len: usize,
    quant_bits: u8,
    decorr: bool,
    recoil: RecoilConfig,
) -> Vec<u8> {
    let mask = quant_max(quant_bits) as u16;
    let mut buf = Vec::new();
    let mut zz = Vec::with_capacity(pal_len);
    for c in 0..ncomp {
        zz.clear();
        let mut prev = 0u16;
        for i in 0..pal_len {
            let raw = pal_chans[c][i];
            let cur = if decorr && (c == 1 || c == 2) {
                raw.wrapping_sub(pal_chans[0][i]) & mask
            } else {
                raw
            };
            zz.push(wrap_diff_bits(cur, prev, quant_bits));
            prev = cur;
        }
        encode_u16s_with_recoil(&zz, &mut buf, recoil);
    }
    buf
}

#[allow(clippy::too_many_arguments)]
fn encode_quant_palette(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> Option<Vec<u8>> {
    let max_pal = (count / 4).min(MAX_PALETTE);
    if max_pal == 0 {
        return None;
    }
    let cap = (max_pal.saturating_mul(2)).next_power_of_two().max(64);
    let mask = cap - 1;
    let mut table = vec![0u32; cap];
    let mut unique_keys: Vec<u64> = Vec::with_capacity(max_pal.min(1024));
    let mut raw_ids = Vec::with_capacity(count);

    for v in 0..count {
        let key = pack_tuple_sort_key(chans, ncomp, v);
        let mut h = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        loop {
            let slot = table[h];
            if slot == 0 {
                if unique_keys.len() >= max_pal {
                    return None;
                }
                let id = unique_keys.len() as u16;
                unique_keys.push(key);
                table[h] = (id as u32) + 1;
                raw_ids.push(id);
                break;
            }
            let idx = (slot - 1) as usize;
            if unique_keys[idx] == key {
                raw_ids.push(idx as u16);
                break;
            }
            h = (h + 1) & mask;
        }
    }

    let pal_len = unique_keys.len();
    let mut order: Vec<(u64, u16)> = unique_keys
        .into_iter()
        .enumerate()
        .map(|(i, k)| (k, i as u16))
        .collect();
    order.sort_unstable_by_key(|&(k, _)| k);

    let mut remap = vec![0u16; pal_len];
    let mut pal_chans: [Vec<u16>; 4] = [
        Vec::with_capacity(pal_len),
        Vec::with_capacity(pal_len),
        if ncomp >= 3 {
            Vec::with_capacity(pal_len)
        } else {
            Vec::new()
        },
        if ncomp >= 4 {
            Vec::with_capacity(pal_len)
        } else {
            Vec::new()
        },
    ];
    for (new_id, &(key, old_id)) in order.iter().enumerate() {
        remap[old_id as usize] = new_id as u16;
        pal_chans[0].push((key >> 48) as u16);
        pal_chans[1].push((key >> 32) as u16);
        if ncomp >= 3 {
            pal_chans[2].push((key >> 16) as u16);
        }
        if ncomp >= 4 {
            pal_chans[3].push(key as u16);
        }
    }
    let mut ids = raw_ids;
    for id in &mut ids {
        *id = remap[*id as usize];
    }

    // Encode palette table (optionally with channel decorrelation for ncomp >= 3).
    let pal_raw = encode_palette_chans(&pal_chans, ncomp, pal_len, quant_bits, false, recoil);
    let (decorr_flag, pal_bytes) = if ncomp >= 3 {
        let pal_dec = encode_palette_chans(&pal_chans, ncomp, pal_len, quant_bits, true, recoil);
        if pal_dec.len() < pal_raw.len() {
            (1u8, pal_dec)
        } else {
            (0u8, pal_raw)
        }
    } else {
        (0u8, pal_raw)
    };

    // Walk vertices with neighbor prediction + 15-entry MTF FIFO.
    let mut cmds = Vec::with_capacity(count);
    let mut miss_u16s = Vec::new();
    let mut fifo = [0u16; 15];
    let mut filled = 0usize;
    let mut last_id = 0u16;

    let mut step = |id: u16, pred_id: u16| {
        if id == pred_id {
            cmds.push(0u8);
        } else if let Some(slot) = fifo[..filled].iter().position(|&x| x == id) {
            cmds.push((slot + 1) as u8);
            fifo.copy_within(0..slot, 1);
            fifo[0] = id;
        } else {
            cmds.push(16u8);
            let d = id.wrapping_sub(pred_id) as i16;
            miss_u16s.push(zigzag_i32(d as i32) as u16);
            let end = filled.min(14);
            fifo.copy_within(0..end, 1);
            fifo[0] = id;
            if filled < 15 {
                filled += 1;
            }
        }
    };

    if let Some(plan) = pred_plan {
        for op in &plan.ops {
            let pred_id = if op.kind >= 1 {
                ids[op.a as usize]
            } else {
                last_id
            };
            let id = ids[op.dst as usize];
            step(id, pred_id);
            last_id = id;
        }
    } else {
        for &id in &ids {
            step(id, last_id);
            last_id = id;
        }
    }

    let (cmd_codec, cmd_comp) = if cmds.len() >= 64 {
        let comp = encode_rans_recoil(&cmds, recoil);
        if comp.len() < cmds.len() {
            (1u8, comp)
        } else {
            (0u8, cmds)
        }
    } else {
        (0u8, cmds)
    };

    let mut out = Vec::with_capacity(1 + ncomp * 8 + 3 + pal_bytes.len() + 9 + cmd_comp.len());
    out.push(quant_bits);
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    write_u16_le(&mut out, pal_len as u16);
    out.push(decorr_flag);
    out.extend_from_slice(&pal_bytes);
    out.push(cmd_codec);
    write_u32_le(&mut out, u32::try_from(cmd_comp.len()).ok()?);
    out.extend_from_slice(&cmd_comp);
    write_u32_le(&mut out, u32::try_from(miss_u16s.len()).ok()?);
    encode_u16s_with_recoil(&miss_u16s, &mut out, recoil);
    Some(out)
}

fn decode_quant_palette(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let hdr = read_quant_header(payload, ncomp)?;
    let quant_bits = hdr.quant_bits;
    let mut i = hdr.offset;
    let mask = quant_max(quant_bits) as u16;
    let pal_len = read_u16_le(payload, &mut i)? as usize;
    if pal_len == 0 || pal_len > MAX_PALETTE {
        return Err("pal len");
    }
    if i >= payload.len() {
        return Err("pal hdr");
    }
    let decorr_flag = payload[i];
    i += 1;
    if decorr_flag > 1 || (decorr_flag == 1 && ncomp < 3) {
        return Err("pal decorr");
    }

    let mut pal_chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for ch in pal_chans.iter_mut().take(ncomp) {
        let zz = decode_u16s_at(payload, &mut i, pal_len)?;
        let mut vals = Vec::with_capacity(pal_len);
        let mut prev = 0u16;
        for &z in &zz {
            let cur = unwrap_add_bits(prev, z, quant_bits)?;
            vals.push(cur);
            prev = cur;
        }
        *ch = vals;
    }
    if decorr_flag == 1 {
        for p in 0..pal_len {
            let r = pal_chans[0][p];
            pal_chans[1][p] = pal_chans[1][p].wrapping_add(r) & mask;
            pal_chans[2][p] = pal_chans[2][p].wrapping_add(r) & mask;
        }
    }

    if i >= payload.len() {
        return Err("pal cmd");
    }
    let cmd_codec = payload[i];
    i += 1;
    let cmd_len = read_u32_le(payload, &mut i)? as usize;
    let cmd_end = i.checked_add(cmd_len).ok_or("pal cmd")?;
    if cmd_end > payload.len() {
        return Err("pal cmd");
    }
    let cmds = match cmd_codec {
        0 => {
            if cmd_len != count {
                return Err("pal cmd len");
            }
            payload[i..cmd_end].to_vec()
        }
        1 => decode_rans_recoil(&payload[i..cmd_end], count)?,
        _ => return Err("pal cmd codec"),
    };
    i = cmd_end;

    let miss_count = read_u32_le(payload, &mut i)? as usize;
    if miss_count > count {
        return Err("pal miss count");
    }
    let miss_u16s = decode_u16s_at(payload, &mut i, miss_count)?;
    if i != payload.len() {
        return Err("pal trailing");
    }

    let mut ids = vec![0u16; count];
    let mut fifo = [0u16; 15];
    let mut filled = 0usize;
    let mut last_id = 0u16;
    let mut miss_i = 0usize;
    let pal_len_u16 = pal_len as u16;

    let decode_step = |cmd: u8,
                       pred_id: u16,
                       fifo: &mut [u16; 15],
                       filled: &mut usize,
                       miss_i: &mut usize|
     -> Result<u16, &'static str> {
        match cmd {
            0 => Ok(pred_id),
            1..=15 => {
                let s = (cmd - 1) as usize;
                if s >= *filled {
                    return Err("pal fifo");
                }
                let id = fifo[s];
                fifo.copy_within(0..s, 1);
                fifo[0] = id;
                Ok(id)
            }
            16 => {
                if *miss_i >= miss_u16s.len() {
                    return Err("pal miss eof");
                }
                let z = miss_u16s[*miss_i];
                *miss_i += 1;
                let d = unzigzag_u32(z as u32) as i16;
                let id = pred_id.wrapping_add(d as u16);
                if id >= pal_len_u16 {
                    return Err("pal id");
                }
                let end = (*filled).min(14);
                fifo.copy_within(0..end, 1);
                fifo[0] = id;
                if *filled < 15 {
                    *filled += 1;
                }
                Ok(id)
            }
            _ => Err("pal cmd"),
        }
    };

    if let Some(plan) = pred_plan {
        for (op, &cmd) in plan.ops.iter().zip(cmds.iter()) {
            let pred_id = if op.kind >= 1 {
                ids[op.a as usize]
            } else {
                last_id
            };
            let id = decode_step(cmd, pred_id, &mut fifo, &mut filled, &mut miss_i)?;
            ids[op.dst as usize] = id;
            last_id = id;
        }
    } else {
        for (dst, &cmd) in cmds.iter().enumerate() {
            let id = decode_step(cmd, last_id, &mut fifo, &mut filled, &mut miss_i)?;
            ids[dst] = id;
            last_id = id;
        }
    }

    if miss_i != miss_u16s.len() {
        return Err("pal miss trailing");
    }

    // Pre-dequantize the palette once, then gather directly into output bytes.
    let pal_f32_bytes =
        dequantize_interleave(&pal_chans, &hdr.mins, &hdr.maxs, ncomp, pal_len, quant_bits);
    let stride = ncomp * 4;
    let mut out = Vec::with_capacity(count * stride);
    for &id in &ids {
        let off = (id as usize) * stride;
        out.extend_from_slice(&pal_f32_bytes[off..off + stride]);
    }
    Ok(out)
}

struct QuantHeader {
    quant_bits: u8,
    mins: [f32; 4],
    maxs: [f32; 4],
    offset: usize,
}

fn read_quant_header(payload: &[u8], ncomp: usize) -> Result<QuantHeader, &'static str> {
    let hdr_len = 1usize
        .checked_add(ncomp.checked_mul(8).ok_or("attr payload")?)
        .ok_or("attr payload")?;
    if payload.len() < hdr_len {
        return Err("attr payload");
    }
    let quant_bits = payload[0];
    if !(MIN_QUANT_BITS..=MAX_QUANT_BITS).contains(&quant_bits) {
        return Err("quant bits");
    }
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    let mut i = 1usize;
    for c in 0..ncomp {
        let mn = f32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        i += 4;
        let mx = f32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        i += 4;
        if !mn.is_finite() || !mx.is_finite() {
            return Err("non-finite bounds");
        }
        if mn > mx {
            return Err("invalid bounds");
        }
        mins[c] = mn;
        maxs[c] = mx;
    }
    Ok(QuantHeader {
        quant_bits,
        mins,
        maxs,
        offset: i,
    })
}

fn dequantize_interleave(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
) -> Vec<u8> {
    let qmax_f = quant_max(quant_bits) as f64;
    let mut scales = [0.0f32; 4];
    for c in 0..ncomp {
        let span = (maxs[c] as f64) - (mins[c] as f64);
        scales[c] = if span <= 0.0 || !span.is_finite() {
            0.0
        } else {
            (span / qmax_f) as f32
        };
    }
    let mut out = Vec::with_capacity(count * ncomp * 4);
    match ncomp {
        3 => {
            let (m0, m1, m2) = (mins[0], mins[1], mins[2]);
            let (s0, s1, s2) = (scales[0], scales[1], scales[2]);
            let (c0, c1, c2) = (&chans[0], &chans[1], &chans[2]);
            for v in 0..count {
                out.extend_from_slice(&(m0 + (c0[v] as f32) * s0).to_le_bytes());
                out.extend_from_slice(&(m1 + (c1[v] as f32) * s1).to_le_bytes());
                out.extend_from_slice(&(m2 + (c2[v] as f32) * s2).to_le_bytes());
            }
        }
        2 => {
            let (m0, m1) = (mins[0], mins[1]);
            let (s0, s1) = (scales[0], scales[1]);
            let (c0, c1) = (&chans[0], &chans[1]);
            for v in 0..count {
                out.extend_from_slice(&(m0 + (c0[v] as f32) * s0).to_le_bytes());
                out.extend_from_slice(&(m1 + (c1[v] as f32) * s1).to_le_bytes());
            }
        }
        _ => {
            let active = &chans[..ncomp];
            for v in 0..count {
                for (c, ch) in active.iter().enumerate() {
                    let f = mins[c] + (ch[v] as f32) * scales[c];
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
    }
    out
}

#[inline]
fn sign_nz(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) > v {
        i - 1
    } else {
        i
    }
}

#[inline]
fn oct_decode_unit(qx: i32, qy: i32, inv_m: f32) -> (f32, f32, f32) {
    let mut x = (qx as f32) * inv_m;
    let mut y = (qy as f32) * inv_m;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = (1.0 - y.abs()) * sign_nz(x);
        let oy = (1.0 - x.abs()) * sign_nz(y);
        x = ox;
        y = oy;
    }
    let inv_len = 1.0 / libm_sqrt(x * x + y * y + z * z);
    (x * inv_len, y * inv_len, z * inv_len)
}

/// Precise 2x2 neighborhood octahedral normal quantization (minimizes angular
/// error across all 8 octants and the `nz < 0` fold seam without changing decode).
#[inline]
fn quantize_oct_precise(
    nx: f32,
    ny: f32,
    nz: f32,
    m: i32,
    m_f32: f32,
    inv_m: f32,
) -> (i16, i16) {
    let l1 = nx.abs() + ny.abs() + nz.abs();
    let (mut px, mut py) = if l1 > 0.0 {
        (nx / l1, ny / l1)
    } else {
        (0.0, 0.0)
    };
    if nz < 0.0 {
        let ox = (1.0 - py.abs()) * sign_nz(px);
        let oy = (1.0 - px.abs()) * sign_nz(py);
        px = ox;
        py = oy;
    }
    let fx = floor_i32(px * m_f32).clamp(-m, m);
    let fy = floor_i32(py * m_f32).clamp(-m, m);
    let x1 = (fx + 1).min(m);
    let y1 = (fy + 1).min(m);

    let mut best_qx = fx;
    let mut best_qy = fy;
    let mut best_dot = f32::NEG_INFINITY;
    for (cx, cy) in [(fx, fy), (x1, fy), (fx, y1), (x1, y1)] {
        let (ux, uy, uz) = oct_decode_unit(cx, cy, inv_m);
        let dot = nx * ux + ny * uy + nz * uz;
        if dot > best_dot {
            best_dot = dot;
            best_qx = cx;
            best_qy = cy;
        }
    }
    (best_qx as i16, best_qy as i16)
}

#[inline]
fn oct_wrap_diff(cur: i16, pred: i16, m: i32) -> u16 {
    let w = 2 * m + 1;
    let mut d = (cur as i32) - (pred as i32);
    if d > m {
        d -= w;
    } else if d < -m {
        d += w;
    }
    zigzag_i32(d) as u16
}

#[inline]
fn oct_unwrap_add(pred: i16, z: u16, m: i32) -> Result<i16, &'static str> {
    let max_z = (2 * m) as u32;
    if u32::from(z) > max_z {
        return Err("oct range");
    }
    let w = 2 * m + 1;
    let d = unzigzag_u32(u32::from(z));
    let mut val = (pred as i32) + d;
    if val > m {
        val -= w;
    } else if val < -m {
        val += w;
    }
    Ok(val as i16)
}

fn encode_oct_channels(
    qx: &[i16],
    qy: &[i16],
    oct_bits: u8,
    m: i32,
    pred_mode: u8,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> Vec<u8> {
    let count = qx.len();
    let mut out = Vec::with_capacity(2 + count * 2);
    out.push(oct_bits);
    out.push(pred_mode);
    let mut zz = Vec::with_capacity(count);
    for q in [qx, qy] {
        zz.clear();
        if pred_mode != OCT_PRED_DELTA {
            let plan = pred_plan.expect("pred_plan required for non-delta oct mode");
            let mut last = 0i16;
            for op in &plan.ops {
                let pred = match pred_mode {
                    OCT_PRED_PARALLELOGRAM => match op.kind {
                        3 => (q[op.a as usize] as i32 + q[op.b as usize] as i32
                            - q[op.c as usize] as i32)
                            .clamp(-m, m) as i16,
                        2 => ((q[op.a as usize] as i32 + q[op.b as usize] as i32) >> 1) as i16,
                        1 => q[op.a as usize],
                        _ => last,
                    },
                    _ => {
                        if op.kind >= 1 {
                            q[op.a as usize]
                        } else {
                            last
                        }
                    }
                };
                let cur = q[op.dst as usize];
                zz.push(oct_wrap_diff(cur, pred, m));
                last = cur;
            }
        } else {
            let mut prev = 0i16;
            for &cur in q {
                zz.push(oct_wrap_diff(cur, prev, m));
                prev = cur;
            }
        }
        encode_u16s_with_recoil(&zz, &mut out, recoil);
    }
    out
}

fn encode_oct_normal(
    vals: &[f32],
    count: usize,
    oct_bits: u8,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> Vec<u8> {
    let m = (1i32 << (oct_bits - 1)) - 1;
    let m_f32 = m as f32;
    let inv_m = 1.0f32 / m_f32;
    let mut qx = Vec::with_capacity(count);
    let mut qy = Vec::with_capacity(count);
    for i in 0..count {
        let (x, y) = quantize_oct_precise(
            vals[i * 3],
            vals[i * 3 + 1],
            vals[i * 3 + 2],
            m,
            m_f32,
            inv_m,
        );
        qx.push(x);
        qy.push(y);
    }

    let mut best = encode_oct_channels(&qx, &qy, oct_bits, m, OCT_PRED_DELTA, None, recoil);
    if pred_plan.is_some() {
        for mode in [OCT_PRED_NEIGHBOR, OCT_PRED_PARALLELOGRAM] {
            let cand = encode_oct_channels(&qx, &qy, oct_bits, m, mode, pred_plan, recoil);
            if cand.len() < best.len() {
                best = cand;
            }
        }
    }
    best
}

fn decode_oct_normal(
    payload: &[u8],
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    if payload.len() < 2 {
        return Err("oct empty");
    }
    let oct_bits = payload[0];
    if !matches!(oct_bits, 8 | 10 | 12) {
        return Err("oct bits");
    }
    let pred_mode = payload[1];
    if pred_mode > OCT_PRED_PARALLELOGRAM {
        return Err("oct pred mode");
    }
    let plan = if pred_mode != OCT_PRED_DELTA {
        Some(pred_plan.ok_or("no pred plan")?)
    } else {
        None
    };

    let m = (1i32 << (oct_bits - 1)) - 1;
    let inv_m = 1.0f32 / (m as f32);
    let mut i = 2usize;

    let mut chans = [Vec::new(), Vec::new()];
    for ch in &mut chans {
        let zz = decode_u16s_at(payload, &mut i, count)?;
        if let Some(plan) = plan {
            let mut q = vec![0i16; count];
            let mut last = 0i16;
            for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                let pred = match pred_mode {
                    OCT_PRED_PARALLELOGRAM => match op.kind {
                        3 => (q[op.a as usize] as i32 + q[op.b as usize] as i32
                            - q[op.c as usize] as i32)
                            .clamp(-m, m) as i16,
                        2 => ((q[op.a as usize] as i32 + q[op.b as usize] as i32) >> 1) as i16,
                        1 => q[op.a as usize],
                        _ => last,
                    },
                    _ => {
                        if op.kind >= 1 {
                            q[op.a as usize]
                        } else {
                            last
                        }
                    }
                };
                let cur = oct_unwrap_add(pred, z, m)?;
                q[op.dst as usize] = cur;
                last = cur;
            }
            *ch = q;
        } else {
            let mut q = Vec::with_capacity(count);
            let mut prev = 0i16;
            for &z in &zz {
                let cur = oct_unwrap_add(prev, z, m)?;
                q.push(cur);
                prev = cur;
            }
            *ch = q;
        }
    }
    if i != payload.len() {
        return Err("oct trailing");
    }

    let qx = &chans[0];
    let qy = &chans[1];
    let mut out = Vec::with_capacity(count * 12);
    for v in 0..count {
        let (x, y, z) = oct_decode_unit(qx[v] as i32, qy[v] as i32, inv_m);
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out.extend_from_slice(&z.to_le_bytes());
    }
    Ok(out)
}

fn encode_int_delta(
    bytes: &[u8],
    comp_type: u32,
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    match comp_type {
        5120 | 5121 => {
            let mut vals = vec![0u8; count];
            let mut zz = Vec::with_capacity(count);
            for c in 0..ncomp {
                for (i, slot) in vals.iter_mut().enumerate() {
                    *slot = bytes[i * ncomp + c];
                }
                zz.clear();
                if let Some(plan) = pred_plan {
                    let mut last = 0u8;
                    for op in &plan.ops {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst as usize];
                        let d = cur.wrapping_sub(pred) as i8;
                        zz.push(zigzag_i32(d as i32) as u16);
                        last = cur;
                    }
                } else {
                    let mut prev = 0u8;
                    for &cur in &vals {
                        let d = cur.wrapping_sub(prev) as i8;
                        zz.push(zigzag_i32(d as i32) as u16);
                        prev = cur;
                    }
                }
                encode_u16s_with_recoil(&zz, &mut out, recoil);
            }
        }
        5122 | 5123 => {
            let mut vals = vec![0u16; count];
            let mut zz = Vec::with_capacity(count);
            for c in 0..ncomp {
                for (i, slot) in vals.iter_mut().enumerate() {
                    let off = (i * ncomp + c) * 2;
                    *slot = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
                }
                zz.clear();
                if let Some(plan) = pred_plan {
                    let mut last = 0u16;
                    for op in &plan.ops {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst as usize];
                        let d = cur.wrapping_sub(pred) as i16;
                        zz.push(zigzag_i32(d as i32) as u16);
                        last = cur;
                    }
                } else {
                    let mut prev = 0u16;
                    for &cur in &vals {
                        let d = cur.wrapping_sub(prev) as i16;
                        zz.push(zigzag_i32(d as i32) as u16);
                        prev = cur;
                    }
                }
                encode_u16s_with_recoil(&zz, &mut out, recoil);
            }
        }
        5125 => {
            let mut vals = vec![0u32; count];
            let mut zz = Vec::with_capacity(count);
            for c in 0..ncomp {
                for (i, slot) in vals.iter_mut().enumerate() {
                    let off = (i * ncomp + c) * 4;
                    *slot = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                }
                zz.clear();
                if let Some(plan) = pred_plan {
                    let mut last = 0u32;
                    for op in &plan.ops {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst as usize];
                        let d = cur.wrapping_sub(pred) as i32;
                        zz.push(zigzag_i32(d));
                        last = cur;
                    }
                } else {
                    let mut prev = 0u32;
                    for &cur in &vals {
                        let d = cur.wrapping_sub(prev) as i32;
                        zz.push(zigzag_i32(d));
                        prev = cur;
                    }
                }
                encode_u32s_with_recoil(&zz, &mut out, recoil);
            }
        }
        _ => return Err("ctype"),
    }
    Ok(out)
}

fn decode_int_delta(
    payload: &[u8],
    comp_type: u32,
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let mut i = 0usize;
    match comp_type {
        5120 | 5121 => {
            let mut chans: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for ch in chans.iter_mut().take(ncomp) {
                let zz = decode_u16s_at(payload, &mut i, count)?;
                if let Some(plan) = pred_plan {
                    let mut vals = vec![0u8; count];
                    let mut last = 0u8;
                    for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let d = unzigzag_u32(z as u32) as i8;
                        let cur = pred.wrapping_add(d as u8);
                        vals[op.dst as usize] = cur;
                        last = cur;
                    }
                    *ch = vals;
                } else {
                    let mut vals = Vec::with_capacity(count);
                    let mut prev = 0u8;
                    for &z in &zz {
                        let d = unzigzag_u32(z as u32) as i8;
                        let cur = prev.wrapping_add(d as u8);
                        vals.push(cur);
                        prev = cur;
                    }
                    *ch = vals;
                }
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            let mut out = Vec::with_capacity(count * ncomp);
            for v in 0..count {
                for ch in chans.iter().take(ncomp) {
                    out.push(ch[v]);
                }
            }
            Ok(out)
        }
        5122 | 5123 => {
            let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for ch in chans.iter_mut().take(ncomp) {
                let zz = decode_u16s_at(payload, &mut i, count)?;
                if let Some(plan) = pred_plan {
                    let mut vals = vec![0u16; count];
                    let mut last = 0u16;
                    for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let d = unzigzag_u32(z as u32) as i16;
                        let cur = pred.wrapping_add(d as u16);
                        vals[op.dst as usize] = cur;
                        last = cur;
                    }
                    *ch = vals;
                } else {
                    let mut vals = Vec::with_capacity(count);
                    let mut prev = 0u16;
                    for &z in &zz {
                        let d = unzigzag_u32(z as u32) as i16;
                        let cur = prev.wrapping_add(d as u16);
                        vals.push(cur);
                        prev = cur;
                    }
                    *ch = vals;
                }
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            let mut out = Vec::with_capacity(count * ncomp * 2);
            for v in 0..count {
                for ch in chans.iter().take(ncomp) {
                    out.extend_from_slice(&ch[v].to_le_bytes());
                }
            }
            Ok(out)
        }
        5125 => {
            let mut chans: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for ch in chans.iter_mut().take(ncomp) {
                let zz = decode_u32s_at(payload, &mut i, count)?;
                if let Some(plan) = pred_plan {
                    let mut vals = vec![0u32; count];
                    let mut last = 0u32;
                    for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                        let pred = if op.kind >= 1 {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let d = unzigzag_u32(z);
                        let cur = pred.wrapping_add(d as u32);
                        vals[op.dst as usize] = cur;
                        last = cur;
                    }
                    *ch = vals;
                } else {
                    let mut vals = Vec::with_capacity(count);
                    let mut prev = 0u32;
                    for &z in &zz {
                        let d = unzigzag_u32(z);
                        let cur = prev.wrapping_add(d as u32);
                        vals.push(cur);
                        prev = cur;
                    }
                    *ch = vals;
                }
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            let mut out = Vec::with_capacity(count * ncomp * 4);
            for v in 0..count {
                for ch in chans.iter().take(ncomp) {
                    out.extend_from_slice(&ch[v].to_le_bytes());
                }
            }
            Ok(out)
        }
        _ => Err("ctype"),
    }
}

fn encode_int_raw(bytes: &[u8], recoil: RecoilConfig) -> Vec<u8> {
    if bytes.len() >= 64 {
        let comp = encode_rans_recoil(bytes, recoil);
        if comp.len() < bytes.len() {
            let mut out = Vec::with_capacity(1 + comp.len());
            out.push(1u8);
            out.extend_from_slice(&comp);
            return out;
        }
    }
    let mut out = Vec::with_capacity(1 + bytes.len());
    out.push(0u8);
    out.extend_from_slice(bytes);
    out
}

fn decode_int_raw(payload: &[u8], raw_len: usize) -> Result<Vec<u8>, &'static str> {
    if payload.is_empty() {
        return Err("int raw empty");
    }
    match payload[0] {
        0 => {
            if payload.len() - 1 != raw_len {
                return Err("int raw len");
            }
            Ok(payload[1..].to_vec())
        }
        1 => decode_rans_recoil(&payload[1..], raw_len),
        _ => Err("int raw codec"),
    }
}

pub fn libm_sqrt(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (scaled, post) = if x < f32::MIN_POSITIVE {
        (x * 16_777_216.0, 1.0 / 4096.0)
    } else {
        (x, 1.0)
    };
    let mut g = f32::from_bits((scaled.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..6 {
        g = 0.5 * (g + scaled / g);
    }
    g * post
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_codec::build_pred_plan;
    use alloc::string::String;

    fn to_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn angle_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
        let la = libm_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        let lb = libm_sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        let dot = ((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb)).clamp(-1.0, 1.0);
        dot.acos().to_degrees()
    }

    fn push_unit(dst: &mut Vec<f32>, x: f32, y: f32, z: f32) {
        let len = libm_sqrt(x * x + y * y + z * z);
        if len > 0.0 {
            dst.push(x / len);
            dst.push(y / len);
            dst.push(z / len);
        }
    }

    #[test]
    fn normal_precision_helpers() {
        assert_eq!(NormalPrecision::Bits8.bits(), 8);
        assert_eq!(NormalPrecision::Bits10.bits(), 10);
        assert_eq!(NormalPrecision::from_bits(8), Ok(NormalPrecision::Bits8));
        assert_eq!(NormalPrecision::from_bits(10), Ok(NormalPrecision::Bits10));
        assert!(NormalPrecision::from_bits(9).is_err());
        assert!(NormalPrecision::from_bits(12).is_err());
    }

    #[test]
    fn oct8_and_oct10_dense_sphere_accuracy() {
        // Dense coverage across all 8 octants, nz < 0 fold seams, octant centers, and 6 axis poles.
        let mut normals = Vec::new();
        // 6 axis poles
        for n in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            push_unit(&mut normals, n[0], n[1], n[2]);
        }
        // All 8 octant centers (worst-case octahedral Jacobian regions)
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    push_unit(&mut normals, sx, sy, sz);
                }
            }
        }
        // nz < 0 fold seam stress samples near nx=0, ny=0, and equator nz=0
        for eps in [-1e-4f32, -1e-6, 0.0, 1e-6, 1e-4] {
            for k in 1..20 {
                let t = (k as f32) / 20.0;
                let nz = -(1.0 - t * t).max(0.01).sqrt();
                push_unit(&mut normals, eps, t, nz);
                push_unit(&mut normals, eps, -t, nz);
                push_unit(&mut normals, t, eps, nz);
                push_unit(&mut normals, -t, eps, nz);
                push_unit(&mut normals, t, (1.0 - t * t).sqrt(), eps);
                push_unit(&mut normals, -t, -(1.0 - t * t).sqrt(), eps);
            }
        }
        // Dense Fibonacci sphere (4096 samples covering all 8 octants uniformly)
        let n_fib = 4096usize;
        let golden = core::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        for i in 0..n_fib {
            let y = 1.0 - ((i as f32 + 0.5) / (n_fib as f32)) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * (i as f32);
            push_unit(&mut normals, r * theta.cos(), y, r * theta.sin());
        }

        let count = (normals.len() / 3) as u32;
        let attr = AttrStream {
            name: String::from("NORMAL"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count,
            bytes: to_f32_bytes(&normals),
        };

        // Build a simple triangle fan / strip PredPlan over the samples to exercise causal prediction too.
        let mut indices = Vec::new();
        let mut t = 0u32;
        while t + 2 < count {
            indices.extend_from_slice(&[t, t + 1, t + 2]);
            t += 1;
        }
        let plan = build_pred_plan(&indices, count);

        for (prec, max_deg_limit) in [
            (NormalPrecision::Bits10, 0.20f32),
            (NormalPrecision::Bits8, 0.75f32),
        ] {
            let opts = AttrEncodeOptions {
                normal_precision: prec,
                ..AttrEncodeOptions::default()
            };
            let (tag, payload) =
                encode_attr_with_options(&attr, plan.as_ref(), &opts).expect("encode oct");
            assert_eq!(tag, ATTR_OCT_NORMAL);
            assert_eq!(payload[0], prec.bits());

            let dec_bytes =
                decode_attr(tag, &payload, 5126, 3, count, plan.as_ref()).expect("decode oct");
            let dec = f32s(&dec_bytes).expect("f32s");
            assert_eq!(dec.len(), normals.len());

            let mut max_err = 0.0f32;
            for i in 0..(count as usize) {
                let err = angle_deg(
                    [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]],
                    [dec[i * 3], dec[i * 3 + 1], dec[i * 3 + 2]],
                );
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err <= max_deg_limit,
                "{prec:?} max angular error {max_err:.4}° exceeded {max_deg_limit:.2}°"
            );
            // Axis poles (first 6 samples) must decode with negligible error.
            for i in 0..6 {
                let err = angle_deg(
                    [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]],
                    [dec[i * 3], dec[i * 3 + 1], dec[i * 3 + 2]],
                );
                assert!(err < 1e-3, "{prec:?} pole {i} error {err}");
            }
        }

        // Verify oct8 is strictly smaller than oct10 on the same dense normal stream.
        let (_, p10) = encode_attr_with_options(
            &attr,
            plan.as_ref(),
            &AttrEncodeOptions {
                normal_precision: NormalPrecision::Bits10,
                ..AttrEncodeOptions::default()
            },
        )
        .unwrap();
        let (_, p8) = encode_attr_with_options(
            &attr,
            plan.as_ref(),
            &AttrEncodeOptions {
                normal_precision: NormalPrecision::Bits8,
                ..AttrEncodeOptions::default()
            },
        )
        .unwrap();
        assert!(
            p8.len() < p10.len(),
            "oct8 ({} B) should be smaller than oct10 ({} B)",
            p8.len(),
            p10.len()
        );
    }

    #[test]
    fn adaptive_delta_beats_forced_parallelogram_on_hard_edged_boxes() {
        // Construct an array of disconnected hard-edged architectural CAD boxes
        // where sharp 90-degree corners and non-planar triangle adjacencies
        // cause parallelogram reflection to overshoot, while sequential vertex
        // order is spatially coherent.
        let mut pos = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        // Welded 8-vertex boxes arranged in a row: every face meets adjacent faces
        // at 90 degrees, so parallelogram reflection across box edges lands off-box.
        let n_boxes = 48usize;
        let box_tris: [[u32; 3]; 12] = [
            [0, 1, 2],
            [0, 2, 3], // -Z
            [4, 6, 5],
            [4, 7, 6], // +Z
            [0, 4, 5],
            [0, 5, 1], // -Y
            [3, 2, 6],
            [3, 6, 7], // +Y
            [0, 3, 7],
            [0, 7, 4], // -X
            [1, 5, 6],
            [1, 6, 2], // +X
        ];
        // Also add scrambled triangle-order hard-edged panels with per-triangle vertices
        // whose vertex buffer is ordered along X while triangles connect opposite panels.
        for b in 0..n_boxes {
            let base = (pos.len() / 3) as u32;
            let ox = (b as f32) * 1.5;
            let oy = ((b % 4) as f32) * 0.25;
            let corners = [
                [ox, oy, 0.0],
                [ox + 1.0, oy, 0.0],
                [ox + 1.0, oy + 1.0, 0.0],
                [ox, oy + 1.0, 0.0],
                [ox, oy, 1.0],
                [ox + 1.0, oy, 1.0],
                [ox + 1.0, oy + 1.0, 1.0],
                [ox, oy + 1.0, 1.0],
            ];
            for (k, c) in corners.iter().enumerate() {
                pos.extend_from_slice(c);
                // Hard-edged UV discontinuities across 90-degree edges.
                let u = ((b * 8 + k) as f32) / ((n_boxes * 8) as f32);
                let v = if k % 2 == 0 { 0.0 } else { 1.0 };
                uvs.extend_from_slice(&[u, v]);
            }
            // Interleave faces so PredPlan walks across 90-degree edges constantly.
            for tri in box_tris {
                indices.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
            }
        }

        let vcount = (pos.len() / 3) as u32;
        let plan = build_pred_plan(&indices, vcount).expect("pred plan");
        let opts = AttrEncodeOptions {
            pos_bits: 14,
            ..AttrEncodeOptions::default()
        };

        // Test POSITION: compare adaptive against forced parallelogram.
        let pos_attr = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: vcount,
            bytes: to_f32_bytes(&pos),
        };
        let (mins, maxs) = channel_bounds(&pos, 3, vcount as usize);
        let chans = quantize_soa(&pos, &mins, &maxs, 3, vcount as usize, 14);
        let forced_para = encode_quant_channels(
            &chans,
            &mins,
            &maxs,
            3,
            vcount as usize,
            14,
            Some(&plan),
            opts.recoil,
        );
        let (tag, adaptive) =
            encode_attr_with_options(&pos_attr, Some(&plan), &opts).expect("encode pos");
        assert!(
            adaptive.len() < forced_para.len(),
            "adaptive ({} B, tag={tag}) should beat forced parallelogram ({} B) on hard-edged boxes",
            adaptive.len(),
            forced_para.len()
        );
        let dec_pos =
            decode_attr(tag, &adaptive, 5126, 3, vcount, Some(&plan)).expect("decode pos");
        assert_eq!(dec_pos.len(), pos_attr.bytes.len());

        // Test TEXCOORD_0: compare adaptive against forced parallelogram.
        let uv_attr = AttrStream {
            name: String::from("TEXCOORD_0"),
            comp_type: 5126,
            ncomp: 2,
            normalized: false,
            count: vcount,
            bytes: to_f32_bytes(&uvs),
        };
        let (uv_mins, uv_maxs) = channel_bounds(&uvs, 2, vcount as usize);
        let uv_chans = quantize_soa(&uvs, &uv_mins, &uv_maxs, 2, vcount as usize, 16);
        let forced_uv_para = encode_quant_channels(
            &uv_chans,
            &uv_mins,
            &uv_maxs,
            2,
            vcount as usize,
            16,
            Some(&plan),
            opts.recoil,
        );
        let (uv_tag, adaptive_uv) =
            encode_attr_with_options(&uv_attr, Some(&plan), &opts).expect("encode uv");
        assert!(
            adaptive_uv.len() < forced_uv_para.len(),
            "adaptive UV ({} B, tag={uv_tag}) should beat forced parallelogram ({} B)",
            adaptive_uv.len(),
            forced_uv_para.len()
        );
        let dec_uv =
            decode_attr(uv_tag, &adaptive_uv, 5126, 2, vcount, Some(&plan)).expect("decode uv");
        assert_eq!(dec_uv.len(), uv_attr.bytes.len());
    }

    #[test]
    fn selectable_pos_bits_12_to_16_and_error_bounds() {
        let mut pos = Vec::new();
        for i in 0..256 {
            let t = (i as f32) / 255.0;
            pos.extend_from_slice(&[t * 10.0 - 5.0, (t * 7.0).sin() * 2.0, (t * 3.0).cos()]);
        }
        let attr = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: 256,
            bytes: to_f32_bytes(&pos),
        };

        let mut prev_err = f32::INFINITY;
        for bits in 12..=16u8 {
            let opts = AttrEncodeOptions {
                pos_bits: bits,
                ..AttrEncodeOptions::default()
            };
            let (tag, payload) = encode_attr_with_options(&attr, None, &opts).expect("encode");
            assert_eq!(payload[0], bits);
            let dec = f32s(&decode_attr(tag, &payload, 5126, 3, 256, None).expect("decode"))
                .expect("f32s");
            let mut max_err = 0.0f32;
            for (a, b) in pos.iter().zip(dec.iter()) {
                let d = (a - b).abs();
                if d > max_err {
                    max_err = d;
                }
            }
            // Theoretical max half-step on span 10.0 is 5.0 / ((1 << bits) - 1).
            let bound = 5.0 / ((1u32 << bits) - 1) as f32 + 1e-5;
            assert!(
                max_err <= bound,
                "pos_bits={bits}: max_err={max_err} > bound={bound}"
            );
            assert!(
                max_err <= prev_err + 1e-6,
                "pos_bits={bits}: error did not tighten ({max_err} vs {prev_err})"
            );
            prev_err = max_err;
        }

        // Reject out-of-range pos_bits.
        for bad in [0u8, 8, 11, 17, 32] {
            let opts = AttrEncodeOptions {
                pos_bits: bad,
                ..AttrEncodeOptions::default()
            };
            assert_eq!(encode_attr_with_options(&attr, None, &opts).unwrap_err(), "pos bits");
        }
    }

    #[test]
    fn crack_free_global_grid_bit_identical_boundary_vertices() {
        // Two adjacent architectural wall primitives with asymmetric spans sharing
        // a seam along x = 3.375123 (with a zero-extent flat plane on y = 2.5 in a second check).
        let shared_seam = [
            [3.375_123_f32, 0.0, 0.0],
            [3.375_123, 1.333_333_4, 0.417_213_6],
            [3.375_123, 2.625_789, 1.618_034],
            [3.375_123, 4.0, 2.0],
        ];
        // Primitive A spans x in [-2.5, 3.375123], y in [0.0, 4.0], z in [0.0, 2.0]
        let mut prim_a_pos = Vec::new();
        prim_a_pos.extend_from_slice(&[-2.5f32, 0.0, 0.0, -1.0, 1.5, 0.5, 0.7, 3.2, 1.1]);
        for v in shared_seam {
            prim_a_pos.extend_from_slice(&v);
        }
        // Primitive B spans x in [3.375123, 12.75], y in [-1.25, 4.0], z in [0.0, 3.5]
        let mut prim_b_pos = Vec::new();
        for v in shared_seam {
            prim_b_pos.extend_from_slice(&v);
        }
        prim_b_pos.extend_from_slice(&[6.5f32, -1.25, 0.2, 9.1, 2.1, 2.9, 12.75, 4.0, 3.5]);

        let attr_a = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: (prim_a_pos.len() / 3) as u32,
            bytes: to_f32_bytes(&prim_a_pos),
        };
        let attr_b = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: (prim_b_pos.len() / 3) as u32,
            bytes: to_f32_bytes(&prim_b_pos),
        };

        // Without a shared global grid, differing local AABBs produce seam mismatch.
        let local_opts = AttrEncodeOptions {
            pos_bits: 12,
            global_grid: None,
            ..AttrEncodeOptions::default()
        };
        let (lta, lpa) = encode_attr_with_options(&attr_a, None, &local_opts).unwrap();
        let (ltb, lpb) = encode_attr_with_options(&attr_b, None, &local_opts).unwrap();
        let ldec_a = f32s(&decode_attr(lta, &lpa, 5126, 3, attr_a.count, None).unwrap()).unwrap();
        let ldec_b = f32s(&decode_attr(ltb, &lpb, 5126, 3, attr_b.count, None).unwrap()).unwrap();
        let local_differs = (0..shared_seam.len()).any(|k| {
            (0..3).any(|c| ldec_a[(3 + k) * 3 + c].to_bits() != ldec_b[k * 3 + c].to_bits())
        });
        assert!(local_differs, "local AABBs should disagree on shared seam");

        let global_aabb = GlobalGridAabb {
            min: [-2.5, -1.25, 0.0],
            max: [12.75, 4.0, 3.5],
        };

        for pos_bits in [12u8, 14, 16] {
            let opts = AttrEncodeOptions {
                pos_bits,
                global_grid: Some(global_aabb),
                ..AttrEncodeOptions::default()
            };
            let (tag_a, pay_a) = encode_attr_with_options(&attr_a, None, &opts).expect("enc A");
            let (tag_b, pay_b) = encode_attr_with_options(&attr_b, None, &opts).expect("enc B");
            let dec_a =
                f32s(&decode_attr(tag_a, &pay_a, 5126, 3, attr_a.count, None).expect("dec A"))
                    .unwrap();
            let dec_b =
                f32s(&decode_attr(tag_b, &pay_b, 5126, 3, attr_b.count, None).expect("dec B"))
                    .unwrap();

            // Shared seam vertices are at indices 3..7 in A and 0..4 in B.
            for k in 0..shared_seam.len() {
                let ia = (3 + k) * 3;
                let ib = k * 3;
                for c in 0..3 {
                    assert_eq!(
                        dec_a[ia + c].to_bits(),
                        dec_b[ib + c].to_bits(),
                        "crack at seam vertex {k} axis {c} (pos_bits={pos_bits}): {} vs {}",
                        dec_a[ia + c],
                        dec_b[ib + c]
                    );
                }
            }
        }

        // Zero-extent axis (flat floor at y = 2.5) must quantize & decode cleanly without NaN.
        let flat_aabb = GlobalGridAabb {
            min: [0.0, 2.5, 0.0],
            max: [10.0, 2.5, 10.0],
        };
        let flat_pos = [0.0f32, 2.5, 0.0, 5.0, 2.5, 5.0, 10.0, 2.5, 10.0];
        let flat_attr = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: 3,
            bytes: to_f32_bytes(&flat_pos),
        };
        let flat_opts = AttrEncodeOptions {
            pos_bits: 14,
            global_grid: Some(flat_aabb),
            ..AttrEncodeOptions::default()
        };
        let (ftag, fpay) = encode_attr_with_options(&flat_attr, None, &flat_opts).expect("flat");
        let fdec = f32s(&decode_attr(ftag, &fpay, 5126, 3, 3, None).expect("dec flat")).unwrap();
        for v in 0..3 {
            assert_eq!(fdec[v * 3 + 1].to_bits(), 2.5f32.to_bits());
            assert!(fdec[v * 3].is_finite() && fdec[v * 3 + 2].is_finite());
        }
    }

    #[test]
    fn reject_non_finite_and_corrupt_streams_without_panicking() {
        // Non-finite attribute values rejected.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let attr = AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 1,
                bytes: to_f32_bytes(&[0.0, bad, 1.0]),
            };
            assert_eq!(encode_attr(&attr, None).unwrap_err(), "non-finite attr");

            // Non-finite GlobalGridAabb rejected.
            let good_attr = AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 1,
                bytes: to_f32_bytes(&[0.0, 0.0, 0.0]),
            };
            let bad_opts = AttrEncodeOptions {
                global_grid: Some(GlobalGridAabb {
                    min: [0.0, bad, 0.0],
                    max: [1.0, 1.0, 1.0],
                }),
                ..AttrEncodeOptions::default()
            };
            assert_eq!(
                encode_attr_with_options(&good_attr, None, &bad_opts).unwrap_err(),
                "non-finite bounds"
            );
        }

        // Inverted GlobalGridAabb (min > max) rejected.
        let good_attr = AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: 1,
            bytes: to_f32_bytes(&[0.0, 0.0, 0.0]),
        };
        let inv_opts = AttrEncodeOptions {
            global_grid: Some(GlobalGridAabb {
                min: [2.0, 0.0, 0.0],
                max: [1.0, 1.0, 1.0],
            }),
            ..AttrEncodeOptions::default()
        };
        assert_eq!(
            encode_attr_with_options(&good_attr, None, &inv_opts).unwrap_err(),
            "invalid bounds"
        );

        // Corrupt decode payloads rejected cleanly.
        assert!(decode_attr(99, &[], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_QUANT16_DELTA, &[], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_QUANT16_DELTA, &[11u8; 32], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_QUANT16_DELTA, &[17u8; 32], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_QUANT16_PARALLELOGRAM, &[16u8; 32], 5126, 3, 1, None).is_err());

        // Non-finite and inverted bounds in quantized payload header rejected.
        let mut bad_hdr = vec![16u8];
        bad_hdr.extend_from_slice(&f32::NAN.to_le_bytes());
        bad_hdr.extend_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(
            decode_attr(ATTR_QUANT16_DELTA, &bad_hdr, 5126, 1, 1, None).unwrap_err(),
            "non-finite bounds"
        );
        let mut inv_hdr = vec![16u8];
        inv_hdr.extend_from_slice(&5.0f32.to_le_bytes());
        inv_hdr.extend_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(
            decode_attr(ATTR_QUANT16_DELTA, &inv_hdr, 5126, 1, 1, None).unwrap_err(),
            "invalid bounds"
        );

        // Corrupt octahedral normal payloads rejected.
        assert!(decode_attr(ATTR_OCT_NORMAL, &[], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_OCT_NORMAL, &[8], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_OCT_NORMAL, &[9, 0, 0, 0], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_OCT_NORMAL, &[8, 3, 0, 0], 5126, 3, 1, None).is_err());
        assert!(decode_attr(ATTR_OCT_NORMAL, &[8, 1, 0, 0], 5126, 3, 1, None).is_err());

        // Out-of-range oct8 zigzag symbol (255 > 2*127=254) rejected.
        let mut bad_oct = vec![8u8, OCT_PRED_DELTA];
        encode_u16s_with_recoil(&[255], &mut bad_oct, RecoilConfig::auto());
        encode_u16s_with_recoil(&[0], &mut bad_oct, RecoilConfig::auto());
        assert_eq!(
            decode_attr(ATTR_OCT_NORMAL, &bad_oct, 5126, 3, 1, None).unwrap_err(),
            "oct range"
        );

        // Out-of-range 12-bit quantized zigzag symbol (4096 > 4095) rejected.
        let mut bad_q12 = vec![12u8];
        bad_q12.extend_from_slice(&0.0f32.to_le_bytes());
        bad_q12.extend_from_slice(&1.0f32.to_le_bytes());
        encode_u16s_with_recoil(&[4096], &mut bad_q12, RecoilConfig::auto());
        assert_eq!(
            decode_attr(ATTR_QUANT16_DELTA, &bad_q12, 5126, 1, 1, None).unwrap_err(),
            "quant range"
        );

        // Trailing bytes rejected.
        let (tag, mut pay) = encode_attr(&good_attr, None).expect("encode");
        pay.push(0xAA);
        assert!(decode_attr(tag, &pay, 5126, 3, 1, None).is_err());

        // Truncated payloads rejected at every prefix length.
        let (_, full_pay) = encode_attr(&good_attr, None).expect("encode");
        for len in 0..full_pay.len() {
            assert!(
                decode_attr(tag, &full_pay[..len], 5126, 3, 1, None).is_err(),
                "truncated len={len} should fail"
            );
        }
    }
}
