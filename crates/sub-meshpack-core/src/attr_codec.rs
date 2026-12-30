//! SMP4 attribute codecs: selectable 12..=16-bit SoA fixed-point quantization
//! with crack-free global-grid support, adaptive parallelogram vs delta
//! prediction, reversible channel decorrelation, quantized tuple palette with
//! neighbor/MTF-FIFO coding, selectable 8/10-bit precise octahedral unit
//! normals, and lossless integer attributes.
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::glb::{comp_type_size, f32s, AttrStream};
use crate::index_codec::PredPlan;
use crate::int_codec::{
    decode_u16s_at, decode_u16s_raw_at, decode_u32s_at, encode_u16s_with_recoil,
    encode_u32s_with_recoil, read_u16_le, read_u32_le, unzigzag_u32, write_u16_le, write_u32_le,
    zigzag_i32, DecodedU16s, LaneBuf, MAX_ELEMS,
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
            attr.name.starts_with("COLOR"),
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
    match ncomp {
        3 => {
            let (mut mn0, mut mn1, mut mn2) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let (mut mx0, mut mx1, mut mx2) =
                (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for v in vals[..count * 3].chunks_exact(3) {
                if v[0] < mn0 {
                    mn0 = v[0];
                }
                if v[0] > mx0 {
                    mx0 = v[0];
                }
                if v[1] < mn1 {
                    mn1 = v[1];
                }
                if v[1] > mx1 {
                    mx1 = v[1];
                }
                if v[2] < mn2 {
                    mn2 = v[2];
                }
                if v[2] > mx2 {
                    mx2 = v[2];
                }
            }
            mins[0] = mn0;
            mins[1] = mn1;
            mins[2] = mn2;
            maxs[0] = mx0;
            maxs[1] = mx1;
            maxs[2] = mx2;
        }
        2 => {
            let (mut mn0, mut mn1) = (f32::INFINITY, f32::INFINITY);
            let (mut mx0, mut mx1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for v in vals[..count * 2].chunks_exact(2) {
                if v[0] < mn0 {
                    mn0 = v[0];
                }
                if v[0] > mx0 {
                    mx0 = v[0];
                }
                if v[1] < mn1 {
                    mn1 = v[1];
                }
                if v[1] > mx1 {
                    mx1 = v[1];
                }
            }
            mins[0] = mn0;
            mins[1] = mn1;
            maxs[0] = mx0;
            maxs[1] = mx1;
        }
        _ => {
            for c in 0..ncomp {
                mins[c] = f32::INFINITY;
                maxs[c] = f32::NEG_INFINITY;
            }
            for v in vals[..count * ncomp].chunks_exact(ncomp) {
                for c in 0..ncomp {
                    let x = v[c];
                    if x < mins[c] {
                        mins[c] = x;
                    }
                    if x > maxs[c] {
                        maxs[c] = x;
                    }
                }
            }
        }
    }
    (mins, maxs)
}

#[inline]
fn quant_max(quant_bits: u8) -> u32 {
    (1u32 << quant_bits) - 1
}

#[inline(always)]
fn quantize_u16_scaled(v: f32, mn: f64, scale: f64, qmax_f: f64, qmax: u16) -> u16 {
    let t = ((v as f64) - mn) * scale;
    if !t.is_finite() || t <= 0.0 {
        return 0;
    }
    if t >= qmax_f {
        return qmax;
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

fn quantize_soa(
    vals: &[f32],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
) -> [Vec<u16>; 4] {
    let qmax_u32 = quant_max(quant_bits);
    let qmax = qmax_u32 as u16;
    let qmax_f = qmax_u32 as f64;
    let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for c in 0..ncomp {
        let mn = mins[c] as f64;
        let span = (maxs[c] as f64) - mn;
        if span <= 0.0 || !span.is_finite() {
            chans[c] = vec![0u16; count];
            continue;
        }
        let scale = qmax_f / span;
        let mut q = Vec::with_capacity(count);
        for v in vals[..count * ncomp].chunks_exact(ncomp) {
            q.push(quantize_u16_scaled(v[c], mn, scale, qmax_f, qmax));
        }
        chans[c] = q;
    }
    chans
}

/// Fast correlation pre-check for RGB-style channel decorrelation (`c1 - c0`, `c2 - c0`).
/// Samples up to 512 evenly spaced adjacent pairs and compares estimated delta bit-widths.
fn decorr_looks_promising(chans: &[Vec<u16>; 4], count: usize, quant_bits: u8) -> bool {
    if count < 4 {
        return false;
    }
    let mask = quant_max(quant_bits) as u16;
    let c0 = &chans[0];
    let c1 = &chans[1];
    let c2 = &chans[2];
    let step = (count / 512).max(1);
    let mut raw_bits = 0u64;
    let mut dec_bits = 0u64;
    let mut v = 1usize;
    while v < count {
        let r0 = c0[v];
        let r1 = c1[v];
        let r2 = c2[v];
        let p0 = c0[v - 1];
        let p1 = c1[v - 1];
        let p2 = c2[v - 1];

        let z1 = wrap_diff_bits(r1, p1, quant_bits);
        let z2 = wrap_diff_bits(r2, p2, quant_bits);
        raw_bits += u64::from(16 - z1.leading_zeros()) + u64::from(16 - z2.leading_zeros());

        let d1 = wrap_diff_bits(
            r1.wrapping_sub(r0) & mask,
            p1.wrapping_sub(p0) & mask,
            quant_bits,
        );
        let d2 = wrap_diff_bits(
            r2.wrapping_sub(r0) & mask,
            p2.wrapping_sub(p0) & mask,
            quant_bits,
        );
        dec_bits += u64::from(16 - d1.leading_zeros()) + u64::from(16 - d2.leading_zeros());

        v += step;
    }
    dec_bits < raw_bits
}

fn decorrelate_ch12(
    chans: &[Vec<u16>; 4],
    count: usize,
    mask: u16,
) -> (Vec<u16>, Vec<u16>) {
    let c0 = &chans[0][..count];
    let c1 = &chans[1][..count];
    let c2 = &chans[2][..count];
    let dec1: Vec<u16> = c0
        .iter()
        .zip(c1.iter())
        .map(|(&r, &g)| g.wrapping_sub(r) & mask)
        .collect();
    let dec2: Vec<u16> = c0
        .iter()
        .zip(c2.iter())
        .map(|(&r, &b)| b.wrapping_sub(r) & mask)
        .collect();
    (dec1, dec2)
}

fn encode_quant_channel(
    q: &[u16],
    quant_bits: u8,
    plan: Option<&PredPlan>,
    recoil: RecoilConfig,
    zz: &mut Vec<u16>,
) -> Vec<u8> {
    let qmax = quant_max(quant_bits) as i32;
    zz.clear();
    if let Some(plan) = plan {
        let mut last = 0u16;
        for op in &plan.ops {
            let pred = match op.kind {
                3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                    - i32::from(q[op.c as usize]))
                    .clamp(0, qmax) as u16,
                2 => ((u32::from(q[op.a as usize]) + u32::from(q[op.b as usize])) >> 1) as u16,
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
    let mut out = Vec::new();
    encode_u16s_with_recoil(zz, &mut out, recoil);
    out
}

fn assemble_quant_payload(
    quant_bits: u8,
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    ch_bytes: &[&[u8]; 4],
    data_len: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + ncomp * 8 + data_len);
    out.push(quant_bits);
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    for ch in ch_bytes.iter().take(ncomp) {
        out.extend_from_slice(ch);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_best_quant(
    vals: &[f32],
    ncomp: usize,
    count: usize,
    quant_bits: u8,
    fixed_bounds: Option<GlobalGridAabb>,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
    is_color: bool,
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
    let try_decorr = ncomp >= 3 && (is_color || decorr_looks_promising(&chans, count, quant_bits));

    let mut zz = Vec::with_capacity(count);

    // 1. Sequential delta channels (always evaluated; c0/c3 reused by delta-decorr).
    let mut delta_ch: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut delta_len = 0usize;
    for c in 0..ncomp {
        delta_ch[c] = encode_quant_channel(&chans[c], quant_bits, None, recoil, &mut zz);
        delta_len += delta_ch[c].len();
    }

    let mut best_tag = ATTR_QUANT16_DELTA;
    let mut best_data_len = delta_len;

    // 2. Parallelogram channels (c0/c3 reused by para-decorr; early-aborts when decorr disabled).
    let mut para_ch: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    if let Some(plan) = pred_plan {
        let mut para_len = 0usize;
        let mut aborted = false;
        for c in 0..ncomp {
            para_ch[c] = encode_quant_channel(&chans[c], quant_bits, Some(plan), recoil, &mut zz);
            para_len += para_ch[c].len();
            if !try_decorr && para_len >= best_data_len {
                aborted = true;
                break;
            }
        }
        if !aborted && para_len < best_data_len {
            best_tag = ATTR_QUANT16_PARALLELOGRAM;
            best_data_len = para_len;
        }
    }

    // 3. Reversible RGB channel decorrelation (only when color or correlation check favors it).
    // Channels 0 and 3 are identical to non-decorr, so only channels 1 and 2 are encoded.
    let mut dec_delta_1 = Vec::new();
    let mut dec_delta_2 = Vec::new();
    let mut dec_para_1 = Vec::new();
    let mut dec_para_2 = Vec::new();

    if try_decorr {
        let (dec1, dec2) = decorrelate_ch12(&chans, count, mask);

        let fixed_delta = delta_ch[0].len() + if ncomp == 4 { delta_ch[3].len() } else { 0 };
        if fixed_delta < best_data_len {
            let e1 = encode_quant_channel(&dec1, quant_bits, None, recoil, &mut zz);
            if fixed_delta + e1.len() < best_data_len {
                let e2 = encode_quant_channel(&dec2, quant_bits, None, recoil, &mut zz);
                let total = fixed_delta + e1.len() + e2.len();
                if total < best_data_len {
                    best_tag = ATTR_QUANT16_DELTA_DECORR;
                    best_data_len = total;
                    dec_delta_1 = e1;
                    dec_delta_2 = e2;
                }
            }
        }

        if let Some(plan) = pred_plan {
            let fixed_para = para_ch[0].len() + if ncomp == 4 { para_ch[3].len() } else { 0 };
            if fixed_para < best_data_len {
                let e1 = encode_quant_channel(&dec1, quant_bits, Some(plan), recoil, &mut zz);
                if fixed_para + e1.len() < best_data_len {
                    let e2 = encode_quant_channel(&dec2, quant_bits, Some(plan), recoil, &mut zz);
                    let total = fixed_para + e1.len() + e2.len();
                    if total < best_data_len {
                        best_tag = ATTR_QUANT16_PARA_DECORR;
                        best_data_len = total;
                        dec_para_1 = e1;
                        dec_para_2 = e2;
                    }
                }
            }
        }
    }

    let ch_slices: [&[u8]; 4] = match best_tag {
        ATTR_QUANT16_PARALLELOGRAM => [
            &para_ch[0],
            &para_ch[1],
            &para_ch[2],
            &para_ch[3],
        ],
        ATTR_QUANT16_DELTA_DECORR => [
            &delta_ch[0],
            &dec_delta_1,
            &dec_delta_2,
            &delta_ch[3],
        ],
        ATTR_QUANT16_PARA_DECORR => [
            &para_ch[0],
            &dec_para_1,
            &dec_para_2,
            &para_ch[3],
        ],
        _ => [
            &delta_ch[0],
            &delta_ch[1],
            &delta_ch[2],
            &delta_ch[3],
        ],
    };
    let mut best_payload =
        assemble_quant_payload(quant_bits, &mins, &maxs, ncomp, &ch_slices, best_data_len);

    if count >= 64 && ncomp >= 2 {
        if let Some(cand) = encode_quant_palette(
            &chans,
            &mins,
            &maxs,
            ncomp,
            count,
            quant_bits,
            pred_plan,
            recoil,
            is_color,
            best_payload.len(),
        ) {
            if cand.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_PALETTE;
                best_payload = cand;
            }
        }
    }

    (best_tag, best_payload)
}

#[cfg(test)]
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
    let mut out = Vec::with_capacity(1 + ncomp * 8 + count * ncomp);
    out.push(quant_bits);
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    let mut zz = Vec::with_capacity(count);
    for q in chans.iter().take(ncomp) {
        let ch = encode_quant_channel(q, quant_bits, plan, recoil, &mut zz);
        out.extend_from_slice(&ch);
    }
    out
}

#[inline(always)]
fn unwrap_quant_iter<I: Iterator<Item = u16>, const FULL_U16: bool, const CHECK_RANGE: bool>(
    iter: I,
    count: usize,
    quant_bits: u8,
    plan: Option<&PredPlan>,
) -> Result<Vec<u16>, &'static str> {
    let qmax_u32 = quant_max(quant_bits);
    let qmax_i32 = qmax_u32 as i32;
    let mask = qmax_u32 as u16;
    let mut z_or = 0u16;
    let mut q = vec![0u16; count];

    if let Some(plan) = plan {
        let mut last = 0u16;
        for (op, z) in plan.ops.iter().zip(iter) {
            if CHECK_RANGE {
                z_or |= z;
            }
            let pred = match op.kind {
                3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                    - i32::from(q[op.c as usize]))
                    .clamp(0, qmax_i32) as u16,
                2 => ((u32::from(q[op.a as usize]) + u32::from(q[op.b as usize])) >> 1) as u16,
                1 => q[op.a as usize],
                _ => last,
            };
            let d = unzigzag_u32(u32::from(z)) as u16;
            let cur = if FULL_U16 {
                pred.wrapping_add(d)
            } else {
                pred.wrapping_add(d) & mask
            };
            q[op.dst as usize] = cur;
            last = cur;
        }
    } else {
        let mut prev = 0u16;
        for (dst, z) in q.iter_mut().zip(iter) {
            if CHECK_RANGE {
                z_or |= z;
            }
            let d = unzigzag_u32(u32::from(z)) as u16;
            prev = if FULL_U16 {
                prev.wrapping_add(d)
            } else {
                prev.wrapping_add(d) & mask
            };
            *dst = prev;
        }
    }

    if CHECK_RANGE && u32::from(z_or) > qmax_u32 {
        return Err("quant range");
    }
    Ok(q)
}

fn decode_quant_channel(
    payload: &[u8],
    i: &mut usize,
    count: usize,
    quant_bits: u8,
    plan: Option<&PredPlan>,
) -> Result<Vec<u16>, &'static str> {
    let raw = decode_u16s_raw_at(payload, i, count)?;
    let full_u16 = quant_bits == 16;
    match raw {
        DecodedU16s::Lane1(l0) => {
            // Every byte is <= 255 <= 4095 <= qmax (MIN_QUANT_BITS == 12), so range check is redundant.
            let iter = l0.as_slice().iter().map(|&b| u16::from(b));
            if full_u16 {
                unwrap_quant_iter::<_, true, false>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_iter::<_, false, false>(iter, count, quant_bits, plan)
            }
        }
        DecodedU16s::Lane2(l0, l1) => {
            let iter = l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .map(|(&b0, &b1)| u16::from(b0) | (u16::from(b1) << 8));
            if full_u16 {
                unwrap_quant_iter::<_, true, false>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_iter::<_, false, true>(iter, count, quant_bits, plan)
            }
        }
        DecodedU16s::Vec(mut zz) => {
            if plan.is_none() {
                // Unwrap sequential delta in-place to avoid allocating a second Vec<u16>.
                let qmax_u32 = quant_max(quant_bits);
                let mask = qmax_u32 as u16;
                let mut prev = 0u16;
                if full_u16 {
                    for slot in &mut zz {
                        let d = unzigzag_u32(u32::from(*slot)) as u16;
                        prev = prev.wrapping_add(d);
                        *slot = prev;
                    }
                } else {
                    let mut z_or = 0u16;
                    for slot in &mut zz {
                        let z = *slot;
                        z_or |= z;
                        let d = unzigzag_u32(u32::from(z)) as u16;
                        prev = prev.wrapping_add(d) & mask;
                        *slot = prev;
                    }
                    if u32::from(z_or) > qmax_u32 {
                        return Err("quant range");
                    }
                }
                Ok(zz)
            } else if full_u16 {
                unwrap_quant_iter::<_, true, false>(zz.iter().copied(), count, quant_bits, plan)
            } else {
                unwrap_quant_iter::<_, false, true>(zz.iter().copied(), count, quant_bits, plan)
            }
        }
    }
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
    let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for ch in chans.iter_mut().take(ncomp) {
        *ch = decode_quant_channel(payload, &mut i, count, quant_bits, plan)?;
    }
    if i != payload.len() {
        return Err("attr trailing");
    }
    Ok(dequantize_interleave(
        &chans,
        &hdr.mins,
        &hdr.maxs,
        ncomp,
        count,
        quant_bits,
        decorr,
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

fn encode_palette_chan(
    pal_ch: &[u16],
    quant_bits: u8,
    recoil: RecoilConfig,
    zz: &mut Vec<u16>,
) -> Vec<u8> {
    zz.clear();
    let mut prev = 0u16;
    for &cur in pal_ch {
        zz.push(wrap_diff_bits(cur, prev, quant_bits));
        prev = cur;
    }
    let mut out = Vec::new();
    encode_u16s_with_recoil(zz, &mut out, recoil);
    out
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
    is_color: bool,
    max_budget: usize,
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

    // Encode palette table (reusing invariant channels 0 and 3 when trying decorr).
    let mut zz = Vec::with_capacity(pal_len);
    let mut pal_raw_ch: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut pal_raw_len = 0usize;
    for c in 0..ncomp {
        pal_raw_ch[c] = encode_palette_chan(&pal_chans[c], quant_bits, recoil, &mut zz);
        pal_raw_len += pal_raw_ch[c].len();
    }

    let mut decorr_flag = 0u8;
    let mut pal_dec_1 = Vec::new();
    let mut pal_dec_2 = Vec::new();
    let mut pal_total_len = pal_raw_len;
    if ncomp >= 3 && (is_color || decorr_looks_promising(&pal_chans, pal_len, quant_bits)) {
        let qmask = quant_max(quant_bits) as u16;
        let (dec1, dec2) = decorrelate_ch12(&pal_chans, pal_len, qmask);
        let fixed = pal_raw_ch[0].len() + if ncomp == 4 { pal_raw_ch[3].len() } else { 0 };
        if fixed < pal_raw_len {
            let e1 = encode_palette_chan(&dec1, quant_bits, recoil, &mut zz);
            if fixed + e1.len() < pal_raw_len {
                let e2 = encode_palette_chan(&dec2, quant_bits, recoil, &mut zz);
                let total = fixed + e1.len() + e2.len();
                if total < pal_raw_len {
                    decorr_flag = 1;
                    pal_dec_1 = e1;
                    pal_dec_2 = e2;
                    pal_total_len = total;
                }
            }
        }
    }

    let hdr_overhead = 1 + ncomp * 8 + 3 + pal_total_len + 9;
    if hdr_overhead >= max_budget {
        return None;
    }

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
            if slot == 1 {
                fifo.swap(0, 1);
            } else if slot > 1 {
                fifo.copy_within(0..slot, 1);
                fifo[0] = id;
            }
        } else {
            cmds.push(16u8);
            let d = id.wrapping_sub(pred_id) as i16;
            miss_u16s.push(zigzag_i32(d as i32) as u16);
            fifo.copy_within(0..14, 1);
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

    if hdr_overhead + cmd_comp.len() >= max_budget {
        return None;
    }

    let mut out = Vec::with_capacity(hdr_overhead + cmd_comp.len());
    out.push(quant_bits);
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    write_u16_le(&mut out, pal_len as u16);
    out.push(decorr_flag);
    if decorr_flag == 1 {
        out.extend_from_slice(&pal_raw_ch[0]);
        out.extend_from_slice(&pal_dec_1);
        out.extend_from_slice(&pal_dec_2);
        if ncomp == 4 {
            out.extend_from_slice(&pal_raw_ch[3]);
        }
    } else {
        for ch in pal_raw_ch.iter().take(ncomp) {
            out.extend_from_slice(ch);
        }
    }
    out.push(cmd_codec);
    write_u32_le(&mut out, u32::try_from(cmd_comp.len()).ok()?);
    out.extend_from_slice(&cmd_comp);
    write_u32_le(&mut out, u32::try_from(miss_u16s.len()).ok()?);
    encode_u16s_with_recoil(&miss_u16s, &mut out, recoil);
    Some(out)
}

#[inline(always)]
fn pal_fifo_step(
    cmd: u8,
    pred_id: u16,
    fifo: &mut [u16; 16],
    miss_u16s: &[u16],
    miss_i: &mut usize,
    pal_len_u16: u16,
) -> Result<u16, &'static str> {
    if cmd == 0 {
        return Ok(pred_id);
    }
    if cmd == 16 {
        if *miss_i >= miss_u16s.len() {
            return Err("pal miss eof");
        }
        let z = miss_u16s[*miss_i];
        *miss_i += 1;
        let d = unzigzag_u32(u32::from(z)) as i16;
        let id = pred_id.wrapping_add(d as u16);
        if id >= pal_len_u16 {
            return Err("pal id");
        }
        fifo.copy_within(0..14, 1);
        fifo[0] = id;
        return Ok(id);
    }
    if cmd <= 15 {
        let s = usize::from(cmd - 1);
        let id = fifo[s];
        if id == u16::MAX {
            return Err("pal fifo");
        }
        if s == 1 {
            fifo.swap(0, 1);
        } else if s > 1 {
            let mut k = s;
            while k > 0 {
                fifo[k] = fifo[k - 1];
                k -= 1;
            }
            fifo[0] = id;
        }
        return Ok(id);
    }
    Err("pal cmd")
}

fn gather_palette_fixed<const STRIDE: usize>(
    pal_f32_bytes: &[u8],
    ids: &[u16],
    pal_len: usize,
) -> Vec<u8> {
    let mut pal = vec![[0u8; STRIDE]; pal_len];
    for (dst, src) in pal.iter_mut().zip(pal_f32_bytes.chunks_exact(STRIDE)) {
        dst.copy_from_slice(src);
    }
    let mut out = vec![0u8; ids.len() * STRIDE];
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(STRIDE)) {
        dst.copy_from_slice(&pal[usize::from(id)]);
    }
    out
}

fn decode_palette_seq_fused<const STRIDE: usize>(
    pal_f32_bytes: &[u8],
    pal_len: usize,
    cmds: &[u8],
    miss_u16s: &[u16],
) -> Result<Vec<u8>, &'static str> {
    let mut pal = vec![[0u8; STRIDE]; pal_len];
    for (dst, src) in pal.iter_mut().zip(pal_f32_bytes.chunks_exact(STRIDE)) {
        dst.copy_from_slice(src);
    }
    let mut out = vec![0u8; cmds.len() * STRIDE];
    let mut fifo = [u16::MAX; 16];
    let mut last_id = 0u16;
    let mut miss_i = 0usize;
    let pal_len_u16 = pal_len as u16;
    for (&cmd, dst) in cmds.iter().zip(out.chunks_exact_mut(STRIDE)) {
        let id = pal_fifo_step(cmd, last_id, &mut fifo, miss_u16s, &mut miss_i, pal_len_u16)?;
        dst.copy_from_slice(&pal[usize::from(id)]);
        last_id = id;
    }
    if miss_i != miss_u16s.len() {
        return Err("pal miss trailing");
    }
    Ok(out)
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
        *ch = decode_quant_channel(payload, &mut i, pal_len, quant_bits, None)?;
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
            LaneBuf::Raw(&payload[i..cmd_end])
        }
        1 => LaneBuf::Owned(decode_rans_recoil(&payload[i..cmd_end], count)?),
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

    // Pre-dequantize the palette once (fusing decorr), then decode + gather.
    let pal_f32_bytes = dequantize_interleave(
        &pal_chans,
        &hdr.mins,
        &hdr.maxs,
        ncomp,
        pal_len,
        quant_bits,
        decorr_flag == 1,
    );
    let cmds_slice = cmds.as_slice();

    if let Some(plan) = pred_plan {
        let mut ids = vec![0u16; count];
        let mut fifo = [u16::MAX; 16];
        let mut last_id = 0u16;
        let mut miss_i = 0usize;
        let pal_len_u16 = pal_len as u16;
        for (op, &cmd) in plan.ops.iter().zip(cmds_slice.iter()) {
            let pred_id = if op.kind >= 1 {
                ids[op.a as usize]
            } else {
                last_id
            };
            let id = pal_fifo_step(
                cmd,
                pred_id,
                &mut fifo,
                &miss_u16s,
                &mut miss_i,
                pal_len_u16,
            )?;
            ids[op.dst as usize] = id;
            last_id = id;
        }
        if miss_i != miss_u16s.len() {
            return Err("pal miss trailing");
        }
        let out = match ncomp {
            2 => gather_palette_fixed::<8>(&pal_f32_bytes, &ids, pal_len),
            3 => gather_palette_fixed::<12>(&pal_f32_bytes, &ids, pal_len),
            4 => gather_palette_fixed::<16>(&pal_f32_bytes, &ids, pal_len),
            _ => gather_palette_fixed::<4>(&pal_f32_bytes, &ids, pal_len),
        };
        Ok(out)
    } else {
        match ncomp {
            2 => decode_palette_seq_fused::<8>(&pal_f32_bytes, pal_len, cmds_slice, &miss_u16s),
            3 => decode_palette_seq_fused::<12>(&pal_f32_bytes, pal_len, cmds_slice, &miss_u16s),
            4 => decode_palette_seq_fused::<16>(&pal_f32_bytes, pal_len, cmds_slice, &miss_u16s),
            _ => decode_palette_seq_fused::<4>(&pal_f32_bytes, pal_len, cmds_slice, &miss_u16s),
        }
    }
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
    decorr: bool,
) -> Vec<u8> {
    let qmax_u32 = quant_max(quant_bits);
    let qmax_f = qmax_u32 as f64;
    let mask = qmax_u32 as u16;
    let mut scales = [0.0f32; 4];
    for c in 0..ncomp {
        let span = (maxs[c] as f64) - (mins[c] as f64);
        scales[c] = if span <= 0.0 || !span.is_finite() {
            0.0
        } else {
            (span / qmax_f) as f32
        };
    }
    let mut out = vec![0u8; count * ncomp * 4];
    match ncomp {
        3 => {
            let (m0, m1, m2) = (mins[0], mins[1], mins[2]);
            let (s0, s1, s2) = (scales[0], scales[1], scales[2]);
            let (c0, c1, c2) = (&chans[0][..count], &chans[1][..count], &chans[2][..count]);
            if decorr {
                for (((&q0, &q1), &q2), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(out.chunks_exact_mut(12))
                {
                    let g = q1.wrapping_add(q0) & mask;
                    let b = q2.wrapping_add(q0) & mask;
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (g as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (b as f32) * s2).to_le_bytes());
                }
            } else {
                for (((&q0, &q1), &q2), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(out.chunks_exact_mut(12))
                {
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (q2 as f32) * s2).to_le_bytes());
                }
            }
        }
        2 => {
            let (m0, m1) = (mins[0], mins[1]);
            let (s0, s1) = (scales[0], scales[1]);
            let (c0, c1) = (&chans[0][..count], &chans[1][..count]);
            for ((&q0, &q1), dst) in c0.iter().zip(c1.iter()).zip(out.chunks_exact_mut(8)) {
                dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
            }
        }
        4 => {
            let (m0, m1, m2, m3) = (mins[0], mins[1], mins[2], mins[3]);
            let (s0, s1, s2, s3) = (scales[0], scales[1], scales[2], scales[3]);
            let (c0, c1, c2, c3) = (
                &chans[0][..count],
                &chans[1][..count],
                &chans[2][..count],
                &chans[3][..count],
            );
            if decorr {
                for ((((&q0, &q1), &q2), &q3), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(c3.iter())
                    .zip(out.chunks_exact_mut(16))
                {
                    let g = q1.wrapping_add(q0) & mask;
                    let b = q2.wrapping_add(q0) & mask;
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (g as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (b as f32) * s2).to_le_bytes());
                    dst[12..16].copy_from_slice(&(m3 + (q3 as f32) * s3).to_le_bytes());
                }
            } else {
                for ((((&q0, &q1), &q2), &q3), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(c3.iter())
                    .zip(out.chunks_exact_mut(16))
                {
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (q2 as f32) * s2).to_le_bytes());
                    dst[12..16].copy_from_slice(&(m3 + (q3 as f32) * s3).to_le_bytes());
                }
            }
        }
        _ => {
            let (m0, s0) = (mins[0], scales[0]);
            for (&q0, dst) in chans[0][..count].iter().zip(out.chunks_exact_mut(4)) {
                dst.copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
            }
        }
    }
    out
}

#[inline(always)]
fn sign_nz(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline(always)]
fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) > v {
        i - 1
    } else {
        i
    }
}

/// Zero-division `#![no_std]` reciprocal square root (`3` Newton-Raphson steps,
/// `max_err <= 2.4e-7` over `[0.33, 1.0]`).
#[cfg_attr(feature = "std", allow(dead_code))]
#[inline(always)]
fn fast_rsqrt_nostd(x: f32) -> f32 {
    let x2 = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y
}

#[inline(always)]
fn fast_rsqrt(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        1.0 / x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        fast_rsqrt_nostd(x)
    }
}

#[inline(always)]
fn oct_decode_unnorm(qx: i32, qy: i32, inv_m: f32) -> (f32, f32, f32) {
    let x = (qx as f32) * inv_m;
    let y = (qy as f32) * inv_m;
    let z = 1.0 - x.abs() - y.abs();
    let t = if z < 0.0 { -z } else { 0.0 };
    let x = if x >= 0.0 { x - t } else { x + t };
    let y = if y >= 0.0 { y - t } else { y + t };
    (x, y, z)
}

#[inline(always)]
fn oct_decode_unit(qx: i32, qy: i32, inv_m: f32) -> (f32, f32, f32) {
    let (x, y, z) = oct_decode_unnorm(qx, qy, inv_m);
    let inv_len = fast_rsqrt(x * x + y * y + z * z);
    (x * inv_len, y * inv_len, z * inv_len)
}

/// Precise 2x2 neighborhood octahedral normal quantization (minimizes angular
/// error across all 8 octants and the `nz < 0` fold seam without changing decode).
#[inline(always)]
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
        let inv_l1 = 1.0 / l1;
        (nx * inv_l1, ny * inv_l1)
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
        let (x, y, z) = oct_decode_unnorm(cx, cy, inv_m);
        let dot = (nx * x + ny * y + nz * z) * fast_rsqrt(x * x + y * y + z * z);
        if dot > best_dot {
            best_dot = dot;
            best_qx = cx;
            best_qy = cy;
        }
    }
    (best_qx as i16, best_qy as i16)
}

#[inline(always)]
fn oct_wrap_diff(cur: i16, pred: i16, m: i32) -> u16 {
    let w = 2 * m + 1;
    let mut d = i32::from(cur) - i32::from(pred);
    if d > m {
        d -= w;
    } else if d < -m {
        d += w;
    }
    zigzag_i32(d) as u16
}

#[inline(always)]
fn oct_unwrap_add_unchecked(pred: i16, z: u16, m: i32, w: i32) -> i16 {
    let d = unzigzag_u32(u32::from(z));
    let mut val = i32::from(pred) + d;
    if val > m {
        val -= w;
    } else if val < -m {
        val += w;
    }
    val as i16
}

#[allow(clippy::too_many_arguments)]
fn encode_oct_channels(
    qx: &[i16],
    qy: &[i16],
    oct_bits: u8,
    m: i32,
    pred_mode: u8,
    pred_plan: Option<&PredPlan>,
    recoil: RecoilConfig,
    zz: &mut Vec<u16>,
    best_len: usize,
) -> Option<Vec<u8>> {
    let count = qx.len();
    let mut out = Vec::with_capacity(2 + count * 2);
    out.push(oct_bits);
    out.push(pred_mode);
    for (ch_idx, q) in [qx, qy].into_iter().enumerate() {
        zz.clear();
        match pred_mode {
            OCT_PRED_PARALLELOGRAM => {
                let plan = pred_plan.expect("pred_plan required for non-delta oct mode");
                let mut last = 0i16;
                for op in &plan.ops {
                    let pred = match op.kind {
                        3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                            - i32::from(q[op.c as usize]))
                            .clamp(-m, m) as i16,
                        2 => ((i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])) >> 1)
                            as i16,
                        1 => q[op.a as usize],
                        _ => last,
                    };
                    let cur = q[op.dst as usize];
                    zz.push(oct_wrap_diff(cur, pred, m));
                    last = cur;
                }
            }
            OCT_PRED_NEIGHBOR => {
                let plan = pred_plan.expect("pred_plan required for non-delta oct mode");
                let mut last = 0i16;
                for op in &plan.ops {
                    let pred = if op.kind >= 1 {
                        q[op.a as usize]
                    } else {
                        last
                    };
                    let cur = q[op.dst as usize];
                    zz.push(oct_wrap_diff(cur, pred, m));
                    last = cur;
                }
            }
            _ => {
                let mut prev = 0i16;
                for &cur in q {
                    zz.push(oct_wrap_diff(cur, prev, m));
                    prev = cur;
                }
            }
        }
        encode_u16s_with_recoil(zz, &mut out, recoil);
        if ch_idx == 0 && out.len() >= best_len {
            return None;
        }
    }
    Some(out)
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
    for n in vals[..count * 3].chunks_exact(3) {
        let (x, y) = quantize_oct_precise(n[0], n[1], n[2], m, m_f32, inv_m);
        qx.push(x);
        qy.push(y);
    }

    let mut zz = Vec::with_capacity(count);
    let mut best = encode_oct_channels(
        &qx,
        &qy,
        oct_bits,
        m,
        OCT_PRED_DELTA,
        None,
        recoil,
        &mut zz,
        usize::MAX,
    )
    .expect("delta oct always produced");
    if pred_plan.is_some() {
        for mode in [OCT_PRED_NEIGHBOR, OCT_PRED_PARALLELOGRAM] {
            if let Some(cand) = encode_oct_channels(
                &qx,
                &qy,
                oct_bits,
                m,
                mode,
                pred_plan,
                recoil,
                &mut zz,
                best.len(),
            ) {
                if cand.len() < best.len() {
                    best = cand;
                }
            }
        }
    }
    best
}

#[inline(always)]
fn unwrap_oct_iter<I: Iterator<Item = u16>, const CHECK_RANGE: bool>(
    iter: I,
    count: usize,
    m: i32,
    pred_mode: u8,
    plan: Option<&PredPlan>,
) -> Result<Vec<i16>, &'static str> {
    let w = 2 * m + 1;
    let max_z = (2 * m) as u32;
    let mut max_seen = 0u16;
    let mut q = vec![0i16; count];

    match pred_mode {
        OCT_PRED_PARALLELOGRAM => {
            let plan = plan.expect("pred_plan required");
            let mut last = 0i16;
            for (op, z) in plan.ops.iter().zip(iter) {
                if CHECK_RANGE && z > max_seen {
                    max_seen = z;
                }
                let pred = match op.kind {
                    3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                        - i32::from(q[op.c as usize]))
                        .clamp(-m, m) as i16,
                    2 => ((i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])) >> 1) as i16,
                    1 => q[op.a as usize],
                    _ => last,
                };
                let cur = oct_unwrap_add_unchecked(pred, z, m, w);
                q[op.dst as usize] = cur;
                last = cur;
            }
        }
        OCT_PRED_NEIGHBOR => {
            let plan = plan.expect("pred_plan required");
            let mut last = 0i16;
            for (op, z) in plan.ops.iter().zip(iter) {
                if CHECK_RANGE && z > max_seen {
                    max_seen = z;
                }
                let pred = if op.kind >= 1 {
                    q[op.a as usize]
                } else {
                    last
                };
                let cur = oct_unwrap_add_unchecked(pred, z, m, w);
                q[op.dst as usize] = cur;
                last = cur;
            }
        }
        _ => {
            let mut prev = 0i16;
            for (dst, z) in q.iter_mut().zip(iter) {
                if CHECK_RANGE && z > max_seen {
                    max_seen = z;
                }
                prev = oct_unwrap_add_unchecked(prev, z, m, w);
                *dst = prev;
            }
        }
    }

    if CHECK_RANGE && u32::from(max_seen) > max_z {
        return Err("oct range");
    }
    Ok(q)
}

fn decode_oct_channel(
    payload: &[u8],
    i: &mut usize,
    count: usize,
    m: i32,
    pred_mode: u8,
    plan: Option<&PredPlan>,
) -> Result<Vec<i16>, &'static str> {
    let raw = decode_u16s_raw_at(payload, i, count)?;
    let max_z = (2 * m) as u32;
    match raw {
        DecodedU16s::Lane1(l0) => {
            let iter = l0.as_slice().iter().map(|&b| u16::from(b));
            if max_z >= 255 {
                unwrap_oct_iter::<_, false>(iter, count, m, pred_mode, plan)
            } else {
                unwrap_oct_iter::<_, true>(iter, count, m, pred_mode, plan)
            }
        }
        DecodedU16s::Lane2(l0, l1) => {
            let iter = l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .map(|(&b0, &b1)| u16::from(b0) | (u16::from(b1) << 8));
            unwrap_oct_iter::<_, true>(iter, count, m, pred_mode, plan)
        }
        DecodedU16s::Vec(zz) => {
            unwrap_oct_iter::<_, true>(zz.iter().copied(), count, m, pred_mode, plan)
        }
    }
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

    let qx = decode_oct_channel(payload, &mut i, count, m, pred_mode, plan)?;
    let qy = decode_oct_channel(payload, &mut i, count, m, pred_mode, plan)?;
    if i != payload.len() {
        return Err("oct trailing");
    }

    let mut out = vec![0u8; count * 12];
    for ((&x_q, &y_q), dst) in qx.iter().zip(qy.iter()).zip(out.chunks_exact_mut(12)) {
        let (x, y, z) = oct_decode_unit(i32::from(x_q), i32::from(y_q), inv_m);
        dst[0..4].copy_from_slice(&x.to_le_bytes());
        dst[4..8].copy_from_slice(&y.to_le_bytes());
        dst[8..12].copy_from_slice(&z.to_le_bytes());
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
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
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

    #[test]
    fn fast_rsqrt_nostd_accuracy_over_octahedron_domain() {
        let mut max_err = 0.0f64;
        for k in 0..=10_000usize {
            let x = 0.33f32 + (k as f32) * (0.68f32 / 10_000.0);
            let got = fast_rsqrt_nostd(x) as f64;
            let exact = 1.0 / (x as f64).sqrt();
            let err = (got - exact).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err <= 3e-7,
            "fast_rsqrt_nostd max error {max_err:.3e} exceeded 3e-7"
        );
    }

    #[test]
    fn quant_palette_fifo_and_gather_roundtrip_and_errors() {
        // Exercise ncomp = 2, 3, 4 with both pred_plan = None (fused sequential)
        // and pred_plan = Some (indexed gather), hitting MRU (cmd=1), swap (cmd=2),
        // deep FIFO (cmd=15), and misses (cmd=16).
        for ncomp in [2usize, 3, 4] {
            let pal_size = 24usize;
            let count = 384usize;
            let mut vals = Vec::with_capacity(count * ncomp);
            let mut indices = Vec::new();
            for v in 0..count {
                // Cycle through 16 distinct entries in varied order to trigger all FIFO depths.
                let idx = match v % 20 {
                    0..=3 => v % pal_size,
                    4 => (v - 1) % pal_size,
                    5 => (v - 2) % pal_size,
                    6 => (v + 13) % pal_size,
                    _ => (v * 5 + 3) % pal_size,
                };
                for c in 0..ncomp {
                    vals.push(((idx * (c + 1)) % 31) as f32 / 30.0);
                }
                if v >= 2 && v % 3 == 2 {
                    indices.extend_from_slice(&[(v - 2) as u32, (v - 1) as u32, v as u32]);
                }
            }
            let plan = build_pred_plan(&indices, count as u32).expect("pred plan");
            let (mins, maxs) = channel_bounds(&vals, ncomp, count);
            let chans = quantize_soa(&vals, &mins, &maxs, ncomp, count, 14);

            for p in [None, Some(&plan)] {
                let pay = encode_quant_palette(
                    &chans,
                    &mins,
                    &maxs,
                    ncomp,
                    count,
                    14,
                    p,
                    RecoilConfig::auto(),
                    ncomp == 4,
                    usize::MAX,
                )
                .expect("encode palette");
                let dec_bytes =
                    decode_attr(ATTR_QUANT16_PALETTE, &pay, 5126, ncomp as u8, count as u32, p)
                        .expect("decode palette");
                let dec = f32s(&dec_bytes).expect("f32s");
                assert_eq!(dec.len(), vals.len());
                for (a, b) in vals.iter().zip(dec.iter()) {
                    assert!((a - b).abs() < 1e-3, "ncomp={ncomp}: {a} vs {b}");
                }
            }
        }

        // Empty FIFO slot hit (cmd=1 before any miss) must fail with "pal fifo".
        let mut bad_pal = Vec::new();
        bad_pal.push(14u8);
        for _ in 0..2 {
            bad_pal.extend_from_slice(&0.0f32.to_le_bytes());
            bad_pal.extend_from_slice(&1.0f32.to_le_bytes());
        }
        write_u16_le(&mut bad_pal, 2); // pal_len = 2
        bad_pal.push(0u8); // decorr_flag = 0
        encode_u16s_with_recoil(&[0, 2], &mut bad_pal, RecoilConfig::auto());
        encode_u16s_with_recoil(&[0, 2], &mut bad_pal, RecoilConfig::auto());
        bad_pal.push(0u8); // raw cmds
        write_u32_le(&mut bad_pal, 1); // cmd_len = 1
        bad_pal.push(1u8); // cmd = 1 (FIFO slot 0, still empty!)
        write_u32_le(&mut bad_pal, 0); // miss_count = 0
        assert_eq!(
            decode_attr(ATTR_QUANT16_PALETTE, &bad_pal, 5126, 2, 1, None).unwrap_err(),
            "pal fifo"
        );
    }
}
