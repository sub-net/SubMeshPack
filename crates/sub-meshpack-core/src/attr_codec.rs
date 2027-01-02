//! SMP4 attribute codecs: selectable 12..=16-bit SoA fixed-point quantization
//! with crack-free global-grid support, adaptive parallelogram vs delta
//! prediction, reversible channel decorrelation, quantized tuple palette with
//! neighbor/MTF-FIFO coding, selectable 8/10-bit precise octahedral unit
//! normals, and lossless integer attributes.
//! `#![no_std]` + `alloc`, zero `unsafe`, `wasm32`-safe checked arithmetic.

use crate::glb::{comp_type_size, f32s, AttrStream};
use crate::index_codec::PredPlan;
use crate::int_codec::{
    decode_u16s_at_with_par, decode_u16s_raw_at_with_par, decode_u32s_at_with_par,
    encode_u16s_with_recoil, encode_u32s_with_recoil, read_u16_le, read_u32_le, unzigzag_u32,
    write_u16_le, write_u32_le, zigzag_i32, DecodedU16s, LaneBuf, MAX_ELEMS,
};
use crate::rans::{
    decode_rans_recoil, decode_rans_recoil_serial, encode_rans_recoil, RecoilConfig,
};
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

/// Decoded quantized attribute payload returned by [`crate::decode_quantized`],
/// stopping right after entropy decode and `PredPlan`/delta unwrap so a GPU
/// compute shader can run dequantization, octahedral decode, and palette gather.
#[derive(Clone, Debug)]
pub enum QuantizedAttrData {
    Quant16Soa {
        channels: Vec<Vec<u16>>, // len == ncomp, each len == count
        mins: [f32; 4],
        scales: [f32; 4],
        qmask: u16,
        decorr: bool,
    },
    OctNormal {
        qx: Vec<i16>, // len == count
        qy: Vec<i16>, // len == count
        inv_m: f32,
    },
    PaletteF32 {
        ids: Vec<u16>,     // len == count
        palette: Vec<f32>, // len == pal_len * ncomp
    },
    RawBytes(Vec<u8>),
}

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
    decode_attr_with_par(codec, payload, comp_type, ncomp, count, pred_plan, true)
}

pub(crate) fn decode_attr_with_par(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    ncomp: u8,
    count: u32,
    pred_plan: Option<&PredPlan>,
    allow_par: bool,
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
            decode_quant_channels(payload, ncomp_u, count_u, Some(plan), false, allow_par)
        }
        ATTR_QUANT16_DELTA => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant_channels(payload, ncomp_u, count_u, None, false, allow_par)
        }
        ATTR_QUANT16_PARA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            let plan = pred_plan.ok_or("no pred plan")?;
            if plan.ops.len() != count_u {
                return Err("pred plan len");
            }
            decode_quant_channels(payload, ncomp_u, count_u, Some(plan), true, allow_par)
        }
        ATTR_QUANT16_DELTA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant_channels(payload, ncomp_u, count_u, None, true, allow_par)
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
            decode_quant_palette(payload, ncomp_u, count_u, pred_plan, allow_par)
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
            decode_oct_normal(payload, count_u, pred_plan, allow_par)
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
            decode_int_delta(payload, comp_type, ncomp_u, count_u, pred_plan, allow_par)
        }
        ATTR_INT_RAW => {
            if comp_type == 5126 || count_u == 0 {
                return Err("attr codec");
            }
            decode_int_raw(payload, total_elems * csize, allow_par)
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
    // Sign-extend the wrapped difference within a 16-bit SIMD lane.
    let shift = 16 - quant_bits;
    let d = ((cur.wrapping_sub(pred) << shift) as i16) >> shift;
    ((d << 1) ^ (d >> 15)) as u16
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

fn decorrelate_ch12(chans: &[Vec<u16>; 4], count: usize, mask: u16) -> (Vec<u16>, Vec<u16>) {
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
    // A flat channel quantized to zero remains zero under every predictor.
    if q.first() == Some(&0) && q[1..] == q[..q.len() - 1] {
        zz.resize(q.len(), 0);
    } else if let Some(plan) = plan {
        let mut last = 0u16;
        for op in &plan.ops {
            let pred = match op.kind() {
                3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                    - i32::from(q[op.c as usize]))
                .clamp(0, qmax) as u16,
                2 => ((u32::from(q[op.a as usize]) + u32::from(q[op.b as usize])) >> 1) as u16,
                1 => q[op.a as usize],
                _ => last,
            };
            let cur = q[op.dst() as usize];
            zz.push(wrap_diff_bits(cur, pred, quant_bits));
            last = cur;
        }
    } else if let Some(&first) = q.first() {
        zz.push(wrap_diff_bits(first, 0, quant_bits));
        zz.extend(q.windows(2).map(|p| wrap_diff_bits(p[1], p[0], quant_bits)));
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
        ATTR_QUANT16_PARALLELOGRAM => [&para_ch[0], &para_ch[1], &para_ch[2], &para_ch[3]],
        ATTR_QUANT16_DELTA_DECORR => [&delta_ch[0], &dec_delta_1, &dec_delta_2, &delta_ch[3]],
        ATTR_QUANT16_PARA_DECORR => [&para_ch[0], &dec_para_1, &dec_para_2, &para_ch[3]],
        _ => [&delta_ch[0], &delta_ch[1], &delta_ch[2], &delta_ch[3]],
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
fn unzigzag_u16_lossy(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}

enum RawU16Iter<'a> {
    Slice(core::slice::Iter<'a, u16>),
    Lane1(core::slice::Iter<'a, u8>),
    Lane2(core::iter::Zip<core::slice::Iter<'a, u8>, core::slice::Iter<'a, u8>>),
}

impl Iterator for RawU16Iter<'_> {
    type Item = u16;

    #[inline(always)]
    fn next(&mut self) -> Option<u16> {
        match self {
            RawU16Iter::Slice(it) => it.next().copied(),
            RawU16Iter::Lane1(it) => it.next().map(|&b| u16::from(b)),
            RawU16Iter::Lane2(it) => it
                .next()
                .map(|(&b0, &b1)| u16::from(b0) | (u16::from(b1) << 8)),
        }
    }
}

#[inline]
fn raw_u16_iter<'a>(raw: &'a DecodedU16s<'a>) -> RawU16Iter<'a> {
    match raw {
        DecodedU16s::Vec(v) => RawU16Iter::Slice(v.iter()),
        DecodedU16s::Lane1(l0) => RawU16Iter::Lane1(l0.as_slice().iter()),
        DecodedU16s::Lane2(l0, l1) => {
            RawU16Iter::Lane2(l0.as_slice().iter().zip(l1.as_slice().iter()))
        }
    }
}

#[inline]
fn fill_quant_delta_chunk(
    raw: &DecodedU16s<'_>,
    offset: usize,
    prev: &mut u16,
    mask: u16,
    full_u16: bool,
    z_or: &mut u16,
    dst: &mut [u16],
) {
    let len = dst.len();
    #[cfg(feature = "simd")]
    {
        match raw {
            DecodedU16s::Lane1(l0) => {
                // Every byte is <= 255 <= 4095 <= qmax (MIN_QUANT_BITS == 12), so range check is redundant.
                let s0 = &l0.as_slice()[offset..offset + len];
                #[cfg(target_arch = "x86_64")]
                if let Some(end) = crate::simd::prefix_bytes(s0, *prev, dst) {
                    if !full_u16 {
                        for value in dst {
                            *value &= mask;
                        }
                    }
                    *prev = end & mask;
                    return;
                }
                for (out, &b0) in dst.iter_mut().zip(s0.iter()) {
                    *out = unzigzag_u16_lossy(u16::from(b0));
                }
            }
            DecodedU16s::Lane2(l0, l1) => {
                let s0 = &l0.as_slice()[offset..offset + len];
                let s1 = &l1.as_slice()[offset..offset + len];
                if full_u16 {
                    for (out, (&b0, &b1)) in dst.iter_mut().zip(s0.iter().zip(s1.iter())) {
                        let z = u16::from(b0) | (u16::from(b1) << 8);
                        *out = unzigzag_u16_lossy(z);
                    }
                } else {
                    let mut or_acc = *z_or;
                    for (out, (&b0, &b1)) in dst.iter_mut().zip(s0.iter().zip(s1.iter())) {
                        let z = u16::from(b0) | (u16::from(b1) << 8);
                        or_acc |= z;
                        *out = unzigzag_u16_lossy(z);
                    }
                    *z_or = or_acc;
                }
            }
            DecodedU16s::Vec(v) => {
                let sv = &v[offset..offset + len];
                if full_u16 {
                    for (out, &z) in dst.iter_mut().zip(sv.iter()) {
                        *out = unzigzag_u16_lossy(z);
                    }
                } else {
                    let mut or_acc = *z_or;
                    for (out, &z) in dst.iter_mut().zip(sv.iter()) {
                        or_acc |= z;
                        *out = unzigzag_u16_lossy(z);
                    }
                    *z_or = or_acc;
                }
            }
        }
        let mut end_p = crate::simd::prefix_sum_u16_wrapping(dst, *prev);
        if !full_u16 {
            for slot in dst.iter_mut() {
                *slot &= mask;
            }
            end_p &= mask;
        }
        *prev = end_p;
    }

    #[cfg(not(feature = "simd"))]
    {
        let mut p = *prev;
        match raw {
            DecodedU16s::Lane1(l0) => {
                // Every byte is <= 255 <= 4095 <= qmax (MIN_QUANT_BITS == 12), so range check is redundant.
                let s0 = &l0.as_slice()[offset..offset + len];
                if full_u16 {
                    for (out, &b0) in dst.iter_mut().zip(s0.iter()) {
                        p = p.wrapping_add(unzigzag_u16_lossy(u16::from(b0)));
                        *out = p;
                    }
                } else {
                    for (out, &b0) in dst.iter_mut().zip(s0.iter()) {
                        p = p.wrapping_add(unzigzag_u16_lossy(u16::from(b0))) & mask;
                        *out = p;
                    }
                }
            }
            DecodedU16s::Lane2(l0, l1) => {
                let s0 = &l0.as_slice()[offset..offset + len];
                let s1 = &l1.as_slice()[offset..offset + len];
                if full_u16 {
                    for (out, (&b0, &b1)) in dst.iter_mut().zip(s0.iter().zip(s1.iter())) {
                        let z = u16::from(b0) | (u16::from(b1) << 8);
                        p = p.wrapping_add(unzigzag_u16_lossy(z));
                        *out = p;
                    }
                } else {
                    let mut or_acc = *z_or;
                    for (out, (&b0, &b1)) in dst.iter_mut().zip(s0.iter().zip(s1.iter())) {
                        let z = u16::from(b0) | (u16::from(b1) << 8);
                        or_acc |= z;
                        p = p.wrapping_add(unzigzag_u16_lossy(z)) & mask;
                        *out = p;
                    }
                    *z_or = or_acc;
                }
            }
            DecodedU16s::Vec(v) => {
                let sv = &v[offset..offset + len];
                if full_u16 {
                    for (out, &z) in dst.iter_mut().zip(sv.iter()) {
                        p = p.wrapping_add(unzigzag_u16_lossy(z));
                        *out = p;
                    }
                } else {
                    let mut or_acc = *z_or;
                    for (out, &z) in dst.iter_mut().zip(sv.iter()) {
                        or_acc |= z;
                        p = p.wrapping_add(unzigzag_u16_lossy(z)) & mask;
                        *out = p;
                    }
                    *z_or = or_acc;
                }
            }
        }
        *prev = p;
    }
}

#[cold]
#[inline(never)]
fn cold_err<T>(msg: &'static str) -> Result<T, &'static str> {
    Err(msg)
}

#[inline(always)]
fn unwrap_quant_plan_aos<
    const N: usize,
    const STRIDE: usize,
    const FULL_U16: bool,
    const CHECK_RANGE: bool,
    I: Iterator<Item = [u16; N]>,
>(
    iter: I,
    count: usize,
    quant_bits: u8,
    plan: &PredPlan,
) -> Result<Vec<[u16; STRIDE]>, &'static str> {
    let qmax_u32 = quant_max(quant_bits);
    let qmax_i32 = qmax_u32 as i32;
    let mask = qmax_u32 as u16;
    let mut z_or = 0u16;
    let mut q = vec![[0u16; STRIDE]; count];
    let mut last = [0u16; STRIDE];

    for (op, zs) in plan.ops.iter().zip(iter) {
        let dst = op.dst() as usize;
        let max_idx = dst.max(op.a as usize).max(op.b as usize).max(op.c as usize);
        if max_idx >= q.len() {
            return cold_err("pred plan range");
        }
        let mut cur = [0u16; STRIDE];
        match op.kind() {
            3 => {
                let qa = q[op.a as usize];
                let qb = q[op.b as usize];
                let qc = q[op.c as usize];
                for c in 0..N {
                    let z = zs[c];
                    if CHECK_RANGE {
                        z_or |= z;
                    }
                    let pred = (i32::from(qa[c]) + i32::from(qb[c]) - i32::from(qc[c]))
                        .clamp(0, qmax_i32) as u16;
                    let d = unzigzag_u16_lossy(z);
                    cur[c] = if FULL_U16 {
                        pred.wrapping_add(d)
                    } else {
                        pred.wrapping_add(d) & mask
                    };
                }
            }
            2 => {
                let qa = q[op.a as usize];
                let qb = q[op.b as usize];
                for c in 0..N {
                    let z = zs[c];
                    if CHECK_RANGE {
                        z_or |= z;
                    }
                    let pred = ((u32::from(qa[c]) + u32::from(qb[c])) >> 1) as u16;
                    let d = unzigzag_u16_lossy(z);
                    cur[c] = if FULL_U16 {
                        pred.wrapping_add(d)
                    } else {
                        pred.wrapping_add(d) & mask
                    };
                }
            }
            1 => {
                let qa = q[op.a as usize];
                for c in 0..N {
                    let z = zs[c];
                    if CHECK_RANGE {
                        z_or |= z;
                    }
                    let d = unzigzag_u16_lossy(z);
                    cur[c] = if FULL_U16 {
                        qa[c].wrapping_add(d)
                    } else {
                        qa[c].wrapping_add(d) & mask
                    };
                }
            }
            _ => {
                for c in 0..N {
                    let z = zs[c];
                    if CHECK_RANGE {
                        z_or |= z;
                    }
                    let d = unzigzag_u16_lossy(z);
                    cur[c] = if FULL_U16 {
                        last[c].wrapping_add(d)
                    } else {
                        last[c].wrapping_add(d) & mask
                    };
                }
            }
        }
        q[dst] = cur;
        last = cur;
    }

    if CHECK_RANGE && u32::from(z_or) > qmax_u32 {
        return cold_err("quant range");
    }
    Ok(q)
}

fn unwrap_quant_plan_1<const FULL_U16: bool, const STRIDE: usize>(
    r0: &DecodedU16s<'_>,
    count: usize,
    quant_bits: u8,
    plan: &PredPlan,
) -> Result<Vec<[u16; STRIDE]>, &'static str> {
    match r0 {
        DecodedU16s::Lane1(l0) => unwrap_quant_plan_aos::<1, STRIDE, FULL_U16, false, _>(
            l0.as_slice().iter().map(|&b| [u16::from(b)]),
            count,
            quant_bits,
            plan,
        ),
        DecodedU16s::Lane2(l0, l1) => {
            let iter = l0
                .as_slice()
                .iter()
                .zip(l1.as_slice().iter())
                .map(|(&b0, &b1)| [u16::from(b0) | (u16::from(b1) << 8)]);
            if FULL_U16 {
                unwrap_quant_plan_aos::<1, STRIDE, FULL_U16, false, _>(
                    iter, count, quant_bits, plan,
                )
            } else {
                unwrap_quant_plan_aos::<1, STRIDE, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
        DecodedU16s::Vec(v) => {
            let iter = v.iter().map(|&z| [z]);
            if FULL_U16 {
                unwrap_quant_plan_aos::<1, STRIDE, FULL_U16, false, _>(
                    iter, count, quant_bits, plan,
                )
            } else {
                unwrap_quant_plan_aos::<1, STRIDE, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
    }
}

// Decorrelated colors, planar coordinates and constant weights can
// have all-zero trailing residuals. Every predictor maps zero to zero,
// so these channels need no dependent loads and can stay zero in the
// output tuple. Check the actual data, including any raw high plane.
fn zero_residuals(raw: &DecodedU16s<'_>) -> bool {
    let zero_bytes = |v: &[u8]| v.first() == Some(&0) && v[1..] == v[..v.len() - 1];
    match raw {
        DecodedU16s::Lane1(lo) => zero_bytes(lo.as_slice()),
        DecodedU16s::Lane2(lo, hi) => zero_bytes(lo.as_slice()) && zero_bytes(hi.as_slice()),
        DecodedU16s::Vec(v) => v.first() == Some(&0) && v[1..] == v[..v.len() - 1],
    }
}

fn unwrap_quant_plan_2<const FULL_U16: bool>(
    r0: &DecodedU16s<'_>,
    r1: &DecodedU16s<'_>,
    count: usize,
    quant_bits: u8,
    plan: &PredPlan,
) -> Result<Vec<[u16; 2]>, &'static str> {
    if zero_residuals(r1) {
        return unwrap_quant_plan_1::<FULL_U16, 2>(r0, count, quant_bits, plan);
    }
    match (r0, r1) {
        (DecodedU16s::Lane1(a0), DecodedU16s::Lane1(b0)) => {
            let iter = a0
                .as_slice()
                .iter()
                .zip(b0.as_slice().iter())
                .map(|(&x, &y)| [u16::from(x), u16::from(y)]);
            unwrap_quant_plan_aos::<2, 2, FULL_U16, false, _>(iter, count, quant_bits, plan)
        }
        (DecodedU16s::Lane2(a0, a1), DecodedU16s::Lane2(b0, b1)) => {
            let iter = a0
                .as_slice()
                .iter()
                .zip(a1.as_slice().iter())
                .zip(b0.as_slice().iter().zip(b1.as_slice().iter()))
                .map(|((&x0, &x1), (&y0, &y1))| {
                    [
                        u16::from(x0) | (u16::from(x1) << 8),
                        u16::from(y0) | (u16::from(y1) << 8),
                    ]
                });
            if FULL_U16 {
                unwrap_quant_plan_aos::<2, 2, FULL_U16, false, _>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_plan_aos::<2, 2, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
        _ => {
            let iter = raw_u16_iter(r0).zip(raw_u16_iter(r1)).map(|(x, y)| [x, y]);
            if FULL_U16 {
                unwrap_quant_plan_aos::<2, 2, FULL_U16, false, _>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_plan_aos::<2, 2, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
    }
}

fn unwrap_quant_plan_3<const FULL_U16: bool>(
    r0: &DecodedU16s<'_>,
    r1: &DecodedU16s<'_>,
    r2: &DecodedU16s<'_>,
    count: usize,
    quant_bits: u8,
    plan: &PredPlan,
) -> Result<Vec<[u16; 3]>, &'static str> {
    if zero_residuals(r1) && zero_residuals(r2) {
        return unwrap_quant_plan_1::<FULL_U16, 3>(r0, count, quant_bits, plan);
    }
    match (r0, r1, r2) {
        (DecodedU16s::Lane1(a0), DecodedU16s::Lane1(b0), DecodedU16s::Lane1(c0)) => {
            let iter = a0
                .as_slice()
                .iter()
                .zip(b0.as_slice().iter())
                .zip(c0.as_slice().iter())
                .map(|((&x, &y), &z)| [u16::from(x), u16::from(y), u16::from(z)]);
            unwrap_quant_plan_aos::<3, 3, FULL_U16, false, _>(iter, count, quant_bits, plan)
        }
        (DecodedU16s::Lane2(a0, a1), DecodedU16s::Lane2(b0, b1), DecodedU16s::Lane2(c0, c1)) => {
            let iter = a0
                .as_slice()
                .iter()
                .zip(a1.as_slice().iter())
                .zip(b0.as_slice().iter().zip(b1.as_slice().iter()))
                .zip(c0.as_slice().iter().zip(c1.as_slice().iter()))
                .map(|(((&x0, &x1), (&y0, &y1)), (&z0, &z1))| {
                    [
                        u16::from(x0) | (u16::from(x1) << 8),
                        u16::from(y0) | (u16::from(y1) << 8),
                        u16::from(z0) | (u16::from(z1) << 8),
                    ]
                });
            if FULL_U16 {
                unwrap_quant_plan_aos::<3, 3, FULL_U16, false, _>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_plan_aos::<3, 3, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
        _ => {
            let iter = raw_u16_iter(r0)
                .zip(raw_u16_iter(r1))
                .zip(raw_u16_iter(r2))
                .map(|((x, y), z)| [x, y, z]);
            if FULL_U16 {
                unwrap_quant_plan_aos::<3, 3, FULL_U16, false, _>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_plan_aos::<3, 3, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
    }
}

fn unwrap_quant_plan_4<const FULL_U16: bool>(
    r0: &DecodedU16s<'_>,
    r1: &DecodedU16s<'_>,
    r2: &DecodedU16s<'_>,
    r3: &DecodedU16s<'_>,
    count: usize,
    quant_bits: u8,
    plan: &PredPlan,
) -> Result<Vec<[u16; 4]>, &'static str> {
    if zero_residuals(r1) && zero_residuals(r2) && zero_residuals(r3) {
        return unwrap_quant_plan_1::<FULL_U16, 4>(r0, count, quant_bits, plan);
    }
    match (r0, r1, r2, r3) {
        (
            DecodedU16s::Lane1(a0),
            DecodedU16s::Lane1(b0),
            DecodedU16s::Lane1(c0),
            DecodedU16s::Lane1(d0),
        ) => {
            let iter = a0
                .as_slice()
                .iter()
                .zip(b0.as_slice().iter())
                .zip(c0.as_slice().iter())
                .zip(d0.as_slice().iter())
                .map(|(((&x, &y), &z), &w)| {
                    [u16::from(x), u16::from(y), u16::from(z), u16::from(w)]
                });
            unwrap_quant_plan_aos::<4, 4, FULL_U16, false, _>(iter, count, quant_bits, plan)
        }
        _ => {
            let iter = raw_u16_iter(r0)
                .zip(raw_u16_iter(r1))
                .zip(raw_u16_iter(r2))
                .zip(raw_u16_iter(r3))
                .map(|(((x, y), z), w)| [x, y, z, w]);
            if FULL_U16 {
                unwrap_quant_plan_aos::<4, 4, FULL_U16, false, _>(iter, count, quant_bits, plan)
            } else {
                unwrap_quant_plan_aos::<4, 4, FULL_U16, true, _>(iter, count, quant_bits, plan)
            }
        }
    }
}

#[inline]
fn quant_needs_f64(mins: &[f32; 4], maxs: &[f32; 4], ncomp: usize) -> bool {
    for c in 0..ncomp {
        let span = (maxs[c] as f64) - (mins[c] as f64);
        if span.is_finite() && span > (f32::MAX as f64) {
            return true;
        }
    }
    false
}

#[inline]
fn dequant_f64_to_f32(min: f32, max: f32, q: u16, qmax_f: f64) -> f32 {
    let span = (max as f64) - (min as f64);
    if span <= 0.0 || !span.is_finite() {
        min
    } else {
        ((min as f64) + (q as f64) * span / qmax_f) as f32
    }
}

fn dequantize_aos_to_bytes_f64<const N: usize>(
    q: &[[u16; N]],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    mask: u16,
    decorr: bool,
    qmax_f: f64,
) -> Vec<u8> {
    let mut out = vec![0u8; q.len() * N * 4];
    let stride = N * 4;
    if decorr && N >= 3 {
        for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
            let q0 = v[0];
            let q1 = v[1].wrapping_add(q0) & mask;
            let q2 = v[2].wrapping_add(q0) & mask;
            dst[0..4].copy_from_slice(&dequant_f64_to_f32(mins[0], maxs[0], q0, qmax_f).to_le_bytes());
            dst[4..8].copy_from_slice(&dequant_f64_to_f32(mins[1], maxs[1], q1, qmax_f).to_le_bytes());
            dst[8..12].copy_from_slice(&dequant_f64_to_f32(mins[2], maxs[2], q2, qmax_f).to_le_bytes());
            if N == 4 {
                dst[12..16].copy_from_slice(
                    &dequant_f64_to_f32(mins[3], maxs[3], v[3], qmax_f).to_le_bytes(),
                );
            }
        }
    } else {
        for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
            for c in 0..N {
                dst[c * 4..c * 4 + 4].copy_from_slice(
                    &dequant_f64_to_f32(mins[c], maxs[c], v[c], qmax_f).to_le_bytes(),
                );
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dequantize_interleave_slices_f64(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    qmax_f: f64,
    out: &mut [u8],
) {
    let stride = ncomp * 4;
    for (idx, dst) in out.chunks_exact_mut(stride).take(count).enumerate() {
        let q0 = chans[0][idx];
        dst[0..4].copy_from_slice(&dequant_f64_to_f32(mins[0], maxs[0], q0, qmax_f).to_le_bytes());
        for c in 1..ncomp {
            let mut q = chans[c][idx];
            if decorr && ncomp >= 3 && (c == 1 || c == 2) {
                q = q.wrapping_add(q0) & mask;
            }
            dst[c * 4..c * 4 + 4]
                .copy_from_slice(&dequant_f64_to_f32(mins[c], maxs[c], q, qmax_f).to_le_bytes());
        }
    }
}

fn dequantize_aos_to_bytes<const N: usize>(
    q: &[[u16; N]],
    mins: &[f32; 4],
    scales: &[f32; 4],
    mask: u16,
    decorr: bool,
) -> Vec<u8> {
    let count = q.len();
    let mut out = vec![0u8; count * N * 4];

    #[cfg(feature = "simd")]
    {
        crate::simd::dequantize_aos::<N>(q, mins, scales, mask, decorr, &mut out);
    }

    #[cfg(not(feature = "simd"))]
    {
        let stride = N * 4;
        if decorr && N >= 3 {
            for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
                let q0 = v[0];
                let q1 = v[1].wrapping_add(q0) & mask;
                let q2 = v[2].wrapping_add(q0) & mask;
                dst[0..4].copy_from_slice(&(mins[0] + (q0 as f32) * scales[0]).to_le_bytes());
                dst[4..8].copy_from_slice(&(mins[1] + (q1 as f32) * scales[1]).to_le_bytes());
                dst[8..12].copy_from_slice(&(mins[2] + (q2 as f32) * scales[2]).to_le_bytes());
                if N == 4 {
                    dst[12..16]
                        .copy_from_slice(&(mins[3] + (v[3] as f32) * scales[3]).to_le_bytes());
                }
            }
        } else {
            for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
                for c in 0..N {
                    dst[c * 4..c * 4 + 4]
                        .copy_from_slice(&(mins[c] + (v[c] as f32) * scales[c]).to_le_bytes());
                }
            }
        }
    }

    out
}

fn decode_quant_channel_delta_vec(
    payload: &[u8],
    i: &mut usize,
    count: usize,
    quant_bits: u8,
    allow_par: bool,
) -> Result<Vec<u16>, &'static str> {
    let raw = decode_u16s_raw_at_with_par(payload, i, count, allow_par)?;
    let full_u16 = quant_bits == 16;
    let qmax_u32 = quant_max(quant_bits);
    let mask = qmax_u32 as u16;
    match raw {
        DecodedU16s::Vec(mut zz) => {
            #[cfg(feature = "simd")]
            {
                if full_u16 {
                    for slot in &mut zz {
                        *slot = unzigzag_u16_lossy(*slot);
                    }
                    let _ = crate::simd::prefix_sum_u16_wrapping(&mut zz, 0);
                } else {
                    let mut z_or = 0u16;
                    for slot in &mut zz {
                        let z = *slot;
                        z_or |= z;
                        *slot = unzigzag_u16_lossy(z);
                    }
                    if u32::from(z_or) > qmax_u32 {
                        return Err("quant range");
                    }
                    let _ = crate::simd::prefix_sum_u16_wrapping(&mut zz, 0);
                    for slot in &mut zz {
                        *slot &= mask;
                    }
                }
                Ok(zz)
            }
            #[cfg(not(feature = "simd"))]
            {
                let mut prev = 0u16;
                if full_u16 {
                    for slot in &mut zz {
                        prev = prev.wrapping_add(unzigzag_u16_lossy(*slot));
                        *slot = prev;
                    }
                } else {
                    let mut z_or = 0u16;
                    for slot in &mut zz {
                        let z = *slot;
                        z_or |= z;
                        prev = prev.wrapping_add(unzigzag_u16_lossy(z)) & mask;
                        *slot = prev;
                    }
                    if u32::from(z_or) > qmax_u32 {
                        return Err("quant range");
                    }
                }
                Ok(zz)
            }
        }
        other => {
            let mut out = vec![0u16; count];
            let mut prev = 0u16;
            let mut z_or = 0u16;
            fill_quant_delta_chunk(&other, 0, &mut prev, mask, full_u16, &mut z_or, &mut out);
            if !full_u16 && u32::from(z_or) > qmax_u32 {
                return Err("quant range");
            }
            Ok(out)
        }
    }
}

fn prepare_quant_channels<'a>(
    payload: &'a [u8],
    ncomp: usize,
    count: usize,
    allow_par: bool,
) -> Result<(QuantHeader, [Option<DecodedU16s<'a>>; 4]), &'static str> {
    let hdr = read_quant_header(payload, ncomp)?;
    let mut i = hdr.offset;
    let mut raws: [Option<DecodedU16s<'a>>; 4] = [None, None, None, None];
    for slot in raws.iter_mut().take(ncomp) {
        *slot = Some(decode_u16s_raw_at_with_par(
            payload, &mut i, count, allow_par,
        )?);
    }
    if i != payload.len() {
        return Err("attr trailing");
    }
    Ok((hdr, raws))
}

#[inline]
fn quant_scales(mins: &[f32; 4], maxs: &[f32; 4], ncomp: usize, quant_bits: u8) -> [f32; 4] {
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
    scales
}

fn finish_quant_delta(
    hdr: &QuantHeader,
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    decorr: bool,
) -> Result<Vec<u8>, &'static str> {
    let quant_bits = hdr.quant_bits;
    let qmax_u32 = quant_max(quant_bits);
    let qmax_f = qmax_u32 as f64;
    let mask = qmax_u32 as u16;
    let full_u16 = quant_bits == 16;
    let use_f64 = quant_needs_f64(&hdr.mins, &hdr.maxs, ncomp);
    let scales = quant_scales(&hdr.mins, &hdr.maxs, ncomp, quant_bits);

    const CHUNK: usize = 512;
    let mut out = vec![0u8; count * ncomp * 4];
    let mut bufs = [[0u16; CHUNK]; 4];
    let mut prevs = [0u16; 4];
    let mut z_or = 0u16;
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(CHUNK);
        for c in 0..ncomp {
            fill_quant_delta_chunk(
                raws[c].as_ref().unwrap(),
                offset,
                &mut prevs[c],
                mask,
                full_u16,
                &mut z_or,
                &mut bufs[c][..len],
            );
        }
        if use_f64 {
            dequantize_interleave_slices_f64(
                [
                    &bufs[0][..len],
                    &bufs[1][..len],
                    &bufs[2][..len],
                    &bufs[3][..len],
                ],
                &hdr.mins,
                &hdr.maxs,
                ncomp,
                len,
                mask,
                decorr,
                qmax_f,
                &mut out[offset * ncomp * 4..(offset + len) * ncomp * 4],
            );
        } else {
            dequantize_interleave_slices(
                [
                    &bufs[0][..len],
                    &bufs[1][..len],
                    &bufs[2][..len],
                    &bufs[3][..len],
                ],
                &hdr.mins,
                &scales,
                ncomp,
                len,
                mask,
                decorr,
                &mut out[offset * ncomp * 4..(offset + len) * ncomp * 4],
            );
        }
        offset += len;
    }

    if !full_u16 && u32::from(z_or) > qmax_u32 {
        return Err("quant range");
    }
    Ok(out)
}

fn finish_quant_plan(
    hdr: &QuantHeader,
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    plan: &PredPlan,
    decorr: bool,
) -> Result<Vec<u8>, &'static str> {
    let quant_bits = hdr.quant_bits;
    let qmax_u32 = quant_max(quant_bits);
    let qmax_f = qmax_u32 as f64;
    let mask = qmax_u32 as u16;
    let full_u16 = quant_bits == 16;
    let use_f64 = quant_needs_f64(&hdr.mins, &hdr.maxs, ncomp);
    let scales = quant_scales(&hdr.mins, &hdr.maxs, ncomp, quant_bits);

    match ncomp {
        3 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let r2 = raws[2].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_3::<true>(r0, r1, r2, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_3::<false>(r0, r1, r2, count, quant_bits, plan)?
            };
            Ok(if use_f64 {
                dequantize_aos_to_bytes_f64(&q, &hdr.mins, &hdr.maxs, mask, decorr, qmax_f)
            } else {
                dequantize_aos_to_bytes(&q, &hdr.mins, &scales, mask, decorr)
            })
        }
        2 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_2::<true>(r0, r1, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_2::<false>(r0, r1, count, quant_bits, plan)?
            };
            Ok(if use_f64 {
                dequantize_aos_to_bytes_f64(&q, &hdr.mins, &hdr.maxs, mask, false, qmax_f)
            } else {
                dequantize_aos_to_bytes(&q, &hdr.mins, &scales, mask, false)
            })
        }
        4 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let r2 = raws[2].as_ref().unwrap();
            let r3 = raws[3].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_4::<true>(r0, r1, r2, r3, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_4::<false>(r0, r1, r2, r3, count, quant_bits, plan)?
            };
            Ok(if use_f64 {
                dequantize_aos_to_bytes_f64(&q, &hdr.mins, &hdr.maxs, mask, decorr, qmax_f)
            } else {
                dequantize_aos_to_bytes(&q, &hdr.mins, &scales, mask, decorr)
            })
        }
        _ => {
            let r0 = raws[0].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_1::<true, 1>(r0, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_1::<false, 1>(r0, count, quant_bits, plan)?
            };
            Ok(if use_f64 {
                dequantize_aos_to_bytes_f64(&q, &hdr.mins, &hdr.maxs, mask, false, qmax_f)
            } else {
                dequantize_aos_to_bytes(&q, &hdr.mins, &scales, mask, false)
            })
        }
    }
}

fn aos_to_soa<const N: usize>(q: &[[u16; N]]) -> Vec<Vec<u16>> {
    let count = q.len();
    let mut chans: [Vec<u16>; N] = core::array::from_fn(|_| Vec::with_capacity(count));
    for v in q {
        for c in 0..N {
            chans[c].push(v[c]);
        }
    }
    chans.into_iter().collect()
}

fn finish_quant_delta_quantized(
    hdr: &QuantHeader,
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    decorr: bool,
) -> Result<QuantizedAttrData, &'static str> {
    let quant_bits = hdr.quant_bits;
    let qmax_u32 = quant_max(quant_bits);
    let mask = qmax_u32 as u16;
    let full_u16 = quant_bits == 16;
    let scales = quant_scales(&hdr.mins, &hdr.maxs, ncomp, quant_bits);

    let mut channels = Vec::with_capacity(ncomp);
    let mut z_or = 0u16;
    for raw in raws.iter().take(ncomp) {
        let mut ch = vec![0u16; count];
        let mut prev = 0u16;
        fill_quant_delta_chunk(
            raw.as_ref().unwrap(),
            0,
            &mut prev,
            mask,
            full_u16,
            &mut z_or,
            &mut ch,
        );
        channels.push(ch);
    }

    if !full_u16 && u32::from(z_or) > qmax_u32 {
        return Err("quant range");
    }
    Ok(QuantizedAttrData::Quant16Soa {
        channels,
        mins: hdr.mins,
        scales,
        qmask: mask,
        decorr,
    })
}

fn finish_quant_plan_quantized(
    hdr: &QuantHeader,
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    plan: &PredPlan,
    decorr: bool,
) -> Result<QuantizedAttrData, &'static str> {
    let quant_bits = hdr.quant_bits;
    let mask = quant_max(quant_bits) as u16;
    let full_u16 = quant_bits == 16;
    let scales = quant_scales(&hdr.mins, &hdr.maxs, ncomp, quant_bits);

    let channels = match ncomp {
        3 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let r2 = raws[2].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_3::<true>(r0, r1, r2, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_3::<false>(r0, r1, r2, count, quant_bits, plan)?
            };
            aos_to_soa(&q)
        }
        2 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_2::<true>(r0, r1, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_2::<false>(r0, r1, count, quant_bits, plan)?
            };
            aos_to_soa(&q)
        }
        4 => {
            let r0 = raws[0].as_ref().unwrap();
            let r1 = raws[1].as_ref().unwrap();
            let r2 = raws[2].as_ref().unwrap();
            let r3 = raws[3].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_4::<true>(r0, r1, r2, r3, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_4::<false>(r0, r1, r2, r3, count, quant_bits, plan)?
            };
            aos_to_soa(&q)
        }
        _ => {
            let r0 = raws[0].as_ref().unwrap();
            let q = if full_u16 {
                unwrap_quant_plan_1::<true, 1>(r0, count, quant_bits, plan)?
            } else {
                unwrap_quant_plan_1::<false, 1>(r0, count, quant_bits, plan)?
            };
            aos_to_soa(&q)
        }
    };

    Ok(QuantizedAttrData::Quant16Soa {
        channels,
        mins: hdr.mins,
        scales,
        qmask: mask,
        decorr,
    })
}

fn decode_quant_channels(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    plan: Option<&PredPlan>,
    decorr: bool,
    allow_par: bool,
) -> Result<Vec<u8>, &'static str> {
    let (hdr, raws) = prepare_quant_channels(payload, ncomp, count, allow_par)?;
    if let Some(plan) = plan {
        finish_quant_plan(&hdr, &raws, ncomp, count, plan, decorr)
    } else {
        finish_quant_delta(&hdr, &raws, ncomp, count, decorr)
    }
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
        let mixed = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut h = ((mixed >> 48) ^ (mixed >> 32)) as usize & mask;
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
            let pred_id = if op.has_neighbor() {
                ids[op.a as usize]
            } else {
                last_id
            };
            let id = ids[op.dst() as usize];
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

const PAL_LO_SHIFT: [u128; 8] = {
    let mut a = [0u128; 8];
    let mut s = 1usize;
    while s < 8 {
        a[s] = (1u128 << (s * 16)) - 1;
        s += 1;
    }
    a
};

const PAL_HI_KEEP: [u128; 8] = {
    let mut a = [0u128; 8];
    let mut s = 0usize;
    while s < 7 {
        a[s] = !((1u128 << ((s + 1) * 16)) - 1);
        s += 1;
    }
    a[7] = 0;
    a
};

/// Branchless register-resident 15-entry MTF FIFO backed by two `u128` words
/// (`lo` holds slots `0..8`, `hi` holds slots `8..15`, each 16 bits, `0xFFFF` = empty).
struct PalFifo {
    lo: u128,
    hi: u128,
}

impl PalFifo {
    #[inline(always)]
    fn new() -> Self {
        Self {
            lo: u128::MAX,
            hi: u128::MAX,
        }
    }

    #[inline(always)]
    fn step_nonzero(
        &mut self,
        cmd: u8,
        pred_id: u16,
        miss_u16s: &[u16],
        miss_i: &mut usize,
        pal_len_u16: u16,
    ) -> Result<u16, &'static str> {
        if cmd == 16 {
            let Some(&z) = miss_u16s.get(*miss_i) else {
                return Err("pal miss eof");
            };
            *miss_i += 1;
            let d = unzigzag_u32(u32::from(z)) as i16;
            let id = pred_id.wrapping_add(d as u16);
            if id >= pal_len_u16 {
                return Err("pal id");
            }
            self.hi = (self.hi << 16) | (self.lo >> 112);
            self.lo = (self.lo << 16) | u128::from(id);
            return Ok(id);
        }
        if cmd <= 8 {
            let s = usize::from(cmd - 1);
            let id = (self.lo >> (s * 16)) as u16;
            if id == u16::MAX {
                return Err("pal fifo");
            }
            self.lo =
                (self.lo & PAL_HI_KEEP[s]) | ((self.lo & PAL_LO_SHIFT[s]) << 16) | u128::from(id);
            return Ok(id);
        }
        if cmd <= 15 {
            let hs = usize::from(cmd - 9);
            let id = (self.hi >> (hs * 16)) as u16;
            if id == u16::MAX {
                return Err("pal fifo");
            }
            self.hi = (self.hi & PAL_HI_KEEP[hs])
                | ((self.hi & PAL_LO_SHIFT[hs]) << 16)
                | (self.lo >> 112);
            self.lo = (self.lo << 16) | u128::from(id);
            return Ok(id);
        }
        Err("pal cmd")
    }
}

#[inline]
fn build_padded_palette<const STRIDE: usize>(
    pal_f32_bytes: &[u8],
    pal_len: usize,
) -> (Vec<[u8; STRIDE]>, usize) {
    let cap = pal_len.next_power_of_two();
    let mut pal = vec![[0u8; STRIDE]; cap];
    for (dst, src) in pal[..pal_len]
        .iter_mut()
        .zip(pal_f32_bytes.chunks_exact(STRIDE))
    {
        dst.copy_from_slice(src);
    }
    (pal, cap - 1)
}

#[inline]
fn gather_palette_chunk<const STRIDE: usize>(
    pal: &[[u8; STRIDE]],
    mask: usize,
    ids: &[u16],
    out: &mut [u8],
) {
    // Proves `(usize::from(id) & mask) <= mask < pal.len()` so LLVM elides all 4
    // per-iteration palette bounds checks in the inner loop.
    if pal.is_empty() || mask >= pal.len() {
        return;
    }
    let mut id_chunks = ids.chunks_exact(4);
    let mut out_chunks = out.chunks_exact_mut(STRIDE * 4);
    for (ic, oc) in id_chunks.by_ref().zip(out_chunks.by_ref()) {
        let e0 = &pal[usize::from(ic[0]) & mask];
        let e1 = &pal[usize::from(ic[1]) & mask];
        let e2 = &pal[usize::from(ic[2]) & mask];
        let e3 = &pal[usize::from(ic[3]) & mask];
        oc[..STRIDE].copy_from_slice(e0);
        oc[STRIDE..STRIDE * 2].copy_from_slice(e1);
        oc[STRIDE * 2..STRIDE * 3].copy_from_slice(e2);
        oc[STRIDE * 3..STRIDE * 4].copy_from_slice(e3);
    }
    for (&id, dst) in id_chunks
        .remainder()
        .iter()
        .zip(out_chunks.into_remainder().chunks_exact_mut(STRIDE))
    {
        dst.copy_from_slice(&pal[usize::from(id) & mask]);
    }
}

fn gather_palette_fixed<const STRIDE: usize>(
    pal_f32_bytes: &[u8],
    ids: &[u16],
    pal_len: usize,
    allow_inner_par: bool,
) -> Vec<u8> {
    let (pal, mask) = build_padded_palette::<STRIDE>(pal_f32_bytes, pal_len);
    let mut out = vec![0u8; ids.len() * STRIDE];
    #[cfg(feature = "parallel")]
    if allow_inner_par && ids.len() >= 32_768 {
        use rayon::prelude::*;
        const CHUNK_VERTS: usize = 16_384;
        out.par_chunks_mut(CHUNK_VERTS * STRIDE)
            .zip(ids.par_chunks(CHUNK_VERTS))
            .for_each(|(oc, ic)| gather_palette_chunk::<STRIDE>(&pal, mask, ic, oc));
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = allow_inner_par;
    gather_palette_chunk::<STRIDE>(&pal, mask, ids, &mut out);
    out
}

fn decode_palette_seq_fused<const STRIDE: usize>(
    pal_f32_bytes: &[u8],
    pal_len: usize,
    cmds: &[u8],
    miss_u16s: &[u16],
) -> Result<Vec<u8>, &'static str> {
    let (pal, mask) = build_padded_palette::<STRIDE>(pal_f32_bytes, pal_len);
    let mut out = vec![0u8; cmds.len() * STRIDE];
    let mut fifo = PalFifo::new();
    let mut last_id = 0u16;
    let mut miss_i = 0usize;
    let pal_len_u16 = pal_len as u16;
    for (&cmd, dst) in cmds.iter().zip(out.chunks_exact_mut(STRIDE)) {
        let id = if cmd == 0 {
            last_id
        } else {
            fifo.step_nonzero(cmd, last_id, miss_u16s, &mut miss_i, pal_len_u16)?
        };
        dst.copy_from_slice(&pal[usize::from(id) & mask]);
        last_id = id;
    }
    if miss_i != miss_u16s.len() {
        return Err("pal miss trailing");
    }
    Ok(out)
}

fn decode_palette_ids_plan(
    count: usize,
    pal_len: usize,
    cmds: &[u8],
    miss_u16s: &[u16],
    plan: &PredPlan,
) -> Result<Vec<u16>, &'static str> {
    let mut ids = vec![0u16; count];
    let mut fifo = PalFifo::new();
    let mut last_id = 0u16;
    let mut miss_i = 0usize;
    let pal_len_u16 = pal_len as u16;
    for (op, &cmd) in plan.ops.iter().zip(cmds.iter()) {
        let dst = op.dst() as usize;
        let a = op.a as usize;
        if dst.max(a) >= ids.len() {
            return cold_err("pred plan range");
        }
        let pred_id = if op.has_neighbor() { ids[a] } else { last_id };
        let id = if cmd == 0 {
            pred_id
        } else {
            fifo.step_nonzero(cmd, pred_id, miss_u16s, &mut miss_i, pal_len_u16)?
        };
        ids[dst] = id;
        last_id = id;
    }
    if miss_i != miss_u16s.len() {
        return cold_err("pal miss trailing");
    }
    Ok(ids)
}

struct PreparedPalette<'a> {
    pal_len: usize,
    pal_f32_bytes: Vec<u8>,
    cmds: LaneBuf<'a>,
    miss_u16s: Vec<u16>,
}

fn prepare_quant_palette<'a>(
    payload: &'a [u8],
    ncomp: usize,
    count: usize,
    allow_par: bool,
) -> Result<PreparedPalette<'a>, &'static str> {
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
        *ch = decode_quant_channel_delta_vec(payload, &mut i, pal_len, quant_bits, allow_par)?;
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
        1 => {
            let dec = if allow_par {
                decode_rans_recoil(&payload[i..cmd_end], count)?
            } else {
                decode_rans_recoil_serial(&payload[i..cmd_end], count)?
            };
            LaneBuf::Owned(dec)
        }
        _ => return Err("pal cmd codec"),
    };
    i = cmd_end;

    let miss_count = read_u32_le(payload, &mut i)? as usize;
    if miss_count > count {
        return Err("pal miss count");
    }
    let miss_u16s = decode_u16s_at_with_par(payload, &mut i, miss_count, allow_par)?;
    if i != payload.len() {
        return Err("pal trailing");
    }

    let pal_f32_bytes = dequantize_interleave(
        &pal_chans,
        &hdr.mins,
        &hdr.maxs,
        ncomp,
        pal_len,
        quant_bits,
        decorr_flag == 1,
    );
    Ok(PreparedPalette {
        pal_len,
        pal_f32_bytes,
        cmds,
        miss_u16s,
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_quant_palette(
    ncomp: usize,
    count: usize,
    pal_len: usize,
    pal_f32_bytes: &[u8],
    cmds_slice: &[u8],
    miss_u16s: &[u16],
    pred_plan: Option<&PredPlan>,
    allow_inner_par: bool,
) -> Result<Vec<u8>, &'static str> {
    if let Some(plan) = pred_plan {
        let ids = decode_palette_ids_plan(count, pal_len, cmds_slice, miss_u16s, plan)?;
        Ok(match ncomp {
            2 => gather_palette_fixed::<8>(pal_f32_bytes, &ids, pal_len, allow_inner_par),
            3 => gather_palette_fixed::<12>(pal_f32_bytes, &ids, pal_len, allow_inner_par),
            4 => gather_palette_fixed::<16>(pal_f32_bytes, &ids, pal_len, allow_inner_par),
            _ => gather_palette_fixed::<4>(pal_f32_bytes, &ids, pal_len, allow_inner_par),
        })
    } else {
        match ncomp {
            2 => decode_palette_seq_fused::<8>(pal_f32_bytes, pal_len, cmds_slice, miss_u16s),
            3 => decode_palette_seq_fused::<12>(pal_f32_bytes, pal_len, cmds_slice, miss_u16s),
            4 => decode_palette_seq_fused::<16>(pal_f32_bytes, pal_len, cmds_slice, miss_u16s),
            _ => decode_palette_seq_fused::<4>(pal_f32_bytes, pal_len, cmds_slice, miss_u16s),
        }
    }
}

fn decode_quant_palette(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
    allow_par: bool,
) -> Result<Vec<u8>, &'static str> {
    let p = prepare_quant_palette(payload, ncomp, count, allow_par)?;
    finish_quant_palette(
        ncomp,
        count,
        p.pal_len,
        &p.pal_f32_bytes,
        p.cmds.as_slice(),
        &p.miss_u16s,
        pred_plan,
        allow_par,
    )
}

pub(crate) struct QuantHeader {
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

#[allow(clippy::too_many_arguments)]
fn dequantize_interleave_slices(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) {
    #[cfg(feature = "simd")]
    {
        crate::simd::dequantize_interleave(chans, mins, scales, ncomp, count, mask, decorr, out);
    }
    #[cfg(not(feature = "simd"))]
    {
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
    }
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
    let mask = qmax_u32 as u16;
    let mut out = vec![0u8; count * ncomp * 4];
    if quant_needs_f64(mins, maxs, ncomp) {
        dequantize_interleave_slices_f64(
            [
                chans[0].as_slice(),
                chans[1].as_slice(),
                chans[2].as_slice(),
                chans[3].as_slice(),
            ],
            mins,
            maxs,
            ncomp,
            count,
            mask,
            decorr,
            qmax_u32 as f64,
            &mut out,
        );
    } else {
        let scales = quant_scales(mins, maxs, ncomp, quant_bits);
        dequantize_interleave_slices(
            [
                chans[0].as_slice(),
                chans[1].as_slice(),
                chans[2].as_slice(),
                chans[3].as_slice(),
            ],
            mins,
            &scales,
            ncomp,
            count,
            mask,
            decorr,
            &mut out,
        );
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

/// Division-free reciprocal square root (`2` Newton-Raphson steps over the
/// Quake III initial estimate; `max_err <= 6.23e-6 < 1e-5` over `[0.33, 1.01]`,
/// `< 0.001°` normal error, zero `sqrt`/`div` instructions under both `std` and `no_std`).
#[inline(always)]
fn fast_rsqrt(x: f32) -> f32 {
    let x2 = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y
}

/// Deterministic high-precision reciprocal square root for encoder-side 2x2
/// octahedral cell tie-breaking, producing identical results across `std` and `no_std`.
#[inline(always)]
fn rsqrt_precise(x: f32) -> f32 {
    let xd = f64::from(x);
    let x2 = 0.5 * xd;
    let mut y = f64::from(f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1)));
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y = y * (1.5 - x2 * y * y);
    y as f32
}

#[cfg(test)]
#[inline(always)]
fn fast_rsqrt_nostd(x: f32) -> f32 {
    fast_rsqrt(x)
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
pub(crate) fn oct_decode_unit_one(qx: i32, qy: i32, inv_m: f32) -> (f32, f32, f32) {
    let (x, y, z) = oct_decode_unnorm(qx, qy, inv_m);
    let inv_len = fast_rsqrt(x * x + y * y + z * z);
    (x * inv_len, y * inv_len, z * inv_len)
}

/// Precise 2x2 neighborhood octahedral normal quantization (minimizes angular
/// error across all 8 octants and the `nz < 0` fold seam without changing decode).
#[inline(always)]
fn quantize_oct_precise(nx: f32, ny: f32, nz: f32, m: i32, m_f32: f32, inv_m: f32) -> (i16, i16) {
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
        let dot = (nx * x + ny * y + nz * z) * rsqrt_precise(x * x + y * y + z * z);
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
                    let pred = match op.kind() {
                        3 => (i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])
                            - i32::from(q[op.c as usize]))
                        .clamp(-m, m) as i16,
                        2 => {
                            ((i32::from(q[op.a as usize]) + i32::from(q[op.b as usize])) >> 1)
                                as i16
                        }
                        1 => q[op.a as usize],
                        _ => last,
                    };
                    let cur = q[op.dst() as usize];
                    zz.push(oct_wrap_diff(cur, pred, m));
                    last = cur;
                }
            }
            OCT_PRED_NEIGHBOR => {
                let plan = pred_plan.expect("pred_plan required for non-delta oct mode");
                let mut last = 0i16;
                for op in &plan.ops {
                    let pred = if op.has_neighbor() {
                        q[op.a as usize]
                    } else {
                        last
                    };
                    let cur = q[op.dst() as usize];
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
    // Flat-shaded faces often repeat normals across split vertices. Match
    // bits (including signed zero) before reusing the precise four-way search.
    let mut last = [f32::NAN.to_bits(); 3];
    let mut pair = (0, 0);
    for n in vals[..count * 3].chunks_exact(3) {
        let key = [n[0].to_bits(), n[1].to_bits(), n[2].to_bits()];
        if key != last {
            pair = quantize_oct_precise(n[0], n[1], n[2], m, m_f32, inv_m);
            last = key;
        }
        let (x, y) = pair;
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

#[inline]
fn fill_oct_delta_chunk(
    raw: &DecodedU16s<'_>,
    offset: usize,
    prev: &mut i16,
    m: i32,
    w: i32,
    max_seen: &mut u16,
    dst: &mut [i16],
) {
    let len = dst.len();
    let mut p = *prev;
    let mut mx = *max_seen;

    // Under `simd`, use SIMD wrapping u16 prefix-sum over safe sub-chunks where
    // `|prev| + sub_len * m <= i16::MAX` (oct8: 129*127 = 16383 <= 32767;
    // oct10: 33*511 = 16863 <= 32767), then reduce mod `w = 2^B - 1` via bit-shift + add.
    #[cfg(feature = "simd")]
    if (m == 127 || m == 511) && len >= 16 {
        let sub_cap = if m == 127 { 128usize } else { 32usize };
        let mut tmp = [0u16; 128];
        let mut pos = 0usize;
        while pos < len {
            let n = (len - pos).min(sub_cap);
            let src_off = offset + pos;
            match raw {
                DecodedU16s::Lane1(l0) => {
                    for (t, &b0) in tmp[..n]
                        .iter_mut()
                        .zip(l0.as_slice()[src_off..src_off + n].iter())
                    {
                        let z = u16::from(b0);
                        if z > mx {
                            mx = z;
                        }
                        *t = unzigzag_u16_lossy(z);
                    }
                }
                DecodedU16s::Lane2(l0, l1) => {
                    let s0 = &l0.as_slice()[src_off..src_off + n];
                    let s1 = &l1.as_slice()[src_off..src_off + n];
                    for (t, (&b0, &b1)) in tmp[..n].iter_mut().zip(s0.iter().zip(s1.iter())) {
                        let z = u16::from(b0) | (u16::from(b1) << 8);
                        if z > mx {
                            mx = z;
                        }
                        *t = unzigzag_u16_lossy(z);
                    }
                }
                DecodedU16s::Vec(v) => {
                    for (t, &z) in tmp[..n].iter_mut().zip(v[src_off..src_off + n].iter()) {
                        if z > mx {
                            mx = z;
                        }
                        *t = unzigzag_u16_lossy(z);
                    }
                }
            }
            let _ = crate::simd::prefix_sum_u16_wrapping(&mut tmp[..n], p as u16);
            if m == 127 {
                // |S_j| <= 16383; bias = 65*255 + 127 = 16702 => u in [319, 33085],
                // t = (u & 255) + (u >> 8) in [1, 384] < 2*255.
                for (out, &s) in dst[pos..pos + n].iter_mut().zip(tmp[..n].iter()) {
                    let u = s.wrapping_add(16_702u16);
                    let t = (u & 255) + (u >> 8);
                    let rem = if t >= 255 { t - 255 } else { t };
                    *out = (rem as i16) - 127;
                }
            } else {
                // |S_j| <= 16863; bias = 17*1023 + 511 = 17902 => u in [1039, 34765],
                // t = (u & 1023) + (u >> 10) in [1, 1056] < 2*1023.
                for (out, &s) in dst[pos..pos + n].iter_mut().zip(tmp[..n].iter()) {
                    let u = s.wrapping_add(17_902u16);
                    let t = (u & 1023) + (u >> 10);
                    let rem = if t >= 1023 { t - 1023 } else { t };
                    *out = (rem as i16) - 511;
                }
            }
            p = dst[pos + n - 1];
            pos += n;
        }
        *prev = p;
        *max_seen = mx;
        return;
    }

    match raw {
        DecodedU16s::Lane1(l0) => {
            for (out, &b0) in dst
                .iter_mut()
                .zip(l0.as_slice()[offset..offset + len].iter())
            {
                let z = u16::from(b0);
                if z > mx {
                    mx = z;
                }
                p = oct_unwrap_add_unchecked(p, z, m, w);
                *out = p;
            }
        }
        DecodedU16s::Lane2(l0, l1) => {
            let s0 = &l0.as_slice()[offset..offset + len];
            let s1 = &l1.as_slice()[offset..offset + len];
            for (out, (&b0, &b1)) in dst.iter_mut().zip(s0.iter().zip(s1.iter())) {
                let z = u16::from(b0) | (u16::from(b1) << 8);
                if z > mx {
                    mx = z;
                }
                p = oct_unwrap_add_unchecked(p, z, m, w);
                *out = p;
            }
        }
        DecodedU16s::Vec(v) => {
            for (out, &z) in dst.iter_mut().zip(v[offset..offset + len].iter()) {
                if z > mx {
                    mx = z;
                }
                p = oct_unwrap_add_unchecked(p, z, m, w);
                *out = p;
            }
        }
    }
    *prev = p;
    *max_seen = mx;
}

#[inline(always)]
fn unwrap_oct_plan_pair<const CHECK_RANGE: bool, I: Iterator<Item = (u16, u16)>>(
    iter: I,
    count: usize,
    m: i32,
    pred_mode: u8,
    plan: &PredPlan,
) -> Result<Vec<[i16; 2]>, &'static str> {
    let w = 2 * m + 1;
    let max_z = (2 * m) as u32;
    let mut max_seen = 0u16;
    let mut q = vec![[0i16; 2]; count];
    let mut last = [0i16; 2];

    if pred_mode == OCT_PRED_PARALLELOGRAM {
        for (op, (zx, zy)) in plan.ops.iter().zip(iter) {
            let dst = op.dst() as usize;
            let max_idx = dst.max(op.a as usize).max(op.b as usize).max(op.c as usize);
            if max_idx >= q.len() {
                return cold_err("pred plan range");
            }
            if CHECK_RANGE {
                let zmax = zx.max(zy);
                if zmax > max_seen {
                    max_seen = zmax;
                }
            }
            let (px, py) = match op.kind() {
                3 => {
                    let qa = q[op.a as usize];
                    let qb = q[op.b as usize];
                    let qc = q[op.c as usize];
                    (
                        (i32::from(qa[0]) + i32::from(qb[0]) - i32::from(qc[0])).clamp(-m, m)
                            as i16,
                        (i32::from(qa[1]) + i32::from(qb[1]) - i32::from(qc[1])).clamp(-m, m)
                            as i16,
                    )
                }
                2 => {
                    let qa = q[op.a as usize];
                    let qb = q[op.b as usize];
                    (
                        ((i32::from(qa[0]) + i32::from(qb[0])) >> 1) as i16,
                        ((i32::from(qa[1]) + i32::from(qb[1])) >> 1) as i16,
                    )
                }
                1 => {
                    let qa = q[op.a as usize];
                    (qa[0], qa[1])
                }
                _ => (last[0], last[1]),
            };
            let cx = oct_unwrap_add_unchecked(px, zx, m, w);
            let cy = oct_unwrap_add_unchecked(py, zy, m, w);
            q[dst] = [cx, cy];
            last = [cx, cy];
        }
    } else {
        // OCT_PRED_NEIGHBOR
        for (op, (zx, zy)) in plan.ops.iter().zip(iter) {
            let dst = op.dst() as usize;
            let a = op.a as usize;
            if dst.max(a) >= q.len() {
                return cold_err("pred plan range");
            }
            if CHECK_RANGE {
                let zmax = zx.max(zy);
                if zmax > max_seen {
                    max_seen = zmax;
                }
            }
            let (px, py) = if op.has_neighbor() {
                let qa = q[a];
                (qa[0], qa[1])
            } else {
                (last[0], last[1])
            };
            let cx = oct_unwrap_add_unchecked(px, zx, m, w);
            let cy = oct_unwrap_add_unchecked(py, zy, m, w);
            q[dst] = [cx, cy];
            last = [cx, cy];
        }
    }

    if CHECK_RANGE && u32::from(max_seen) > max_z {
        return cold_err("oct range");
    }
    Ok(q)
}

#[inline]
fn oct_decode_unit_batch(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) {
    #[cfg(feature = "simd")]
    {
        crate::simd::oct_decode_unit(qx, qy, inv_m, out);
    }
    #[cfg(not(feature = "simd"))]
    {
        for ((&x_q, &y_q), dst) in qx.iter().zip(qy.iter()).zip(out.chunks_exact_mut(12)) {
            let (x, y, z) = oct_decode_unit_one(i32::from(x_q), i32::from(y_q), inv_m);
            dst[0..4].copy_from_slice(&x.to_le_bytes());
            dst[4..8].copy_from_slice(&y.to_le_bytes());
            dst[8..12].copy_from_slice(&z.to_le_bytes());
        }
    }
}

fn prepare_oct_normal<'a>(
    payload: &'a [u8],
    count: usize,
    allow_par: bool,
) -> Result<(u8, u8, DecodedU16s<'a>, DecodedU16s<'a>), &'static str> {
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
    let mut i = 2usize;
    let raw_x = decode_u16s_raw_at_with_par(payload, &mut i, count, allow_par)?;
    let raw_y = decode_u16s_raw_at_with_par(payload, &mut i, count, allow_par)?;
    if i != payload.len() {
        return Err("oct trailing");
    }
    Ok((oct_bits, pred_mode, raw_x, raw_y))
}

fn unwrap_oct_plan_to_pairs(
    raw_x: &DecodedU16s<'_>,
    raw_y: &DecodedU16s<'_>,
    count: usize,
    m: i32,
    max_z: u32,
    pred_mode: u8,
    plan: &PredPlan,
) -> Result<Vec<[i16; 2]>, &'static str> {
    match (raw_x, raw_y) {
        (DecodedU16s::Lane1(x0), DecodedU16s::Lane1(y0)) => {
            let iter = x0
                .as_slice()
                .iter()
                .zip(y0.as_slice().iter())
                .map(|(&a, &b)| (u16::from(a), u16::from(b)));
            if max_z >= 255 {
                unwrap_oct_plan_pair::<false, _>(iter, count, m, pred_mode, plan)
            } else {
                unwrap_oct_plan_pair::<true, _>(iter, count, m, pred_mode, plan)
            }
        }
        (DecodedU16s::Lane2(x0, x1), DecodedU16s::Lane2(y0, y1)) => {
            let iter = x0
                .as_slice()
                .iter()
                .zip(x1.as_slice().iter())
                .zip(y0.as_slice().iter().zip(y1.as_slice().iter()))
                .map(|((&a0, &a1), (&b0, &b1))| {
                    (
                        u16::from(a0) | (u16::from(a1) << 8),
                        u16::from(b0) | (u16::from(b1) << 8),
                    )
                });
            unwrap_oct_plan_pair::<true, _>(iter, count, m, pred_mode, plan)
        }
        _ => {
            let iter = raw_u16_iter(raw_x).zip(raw_u16_iter(raw_y));
            unwrap_oct_plan_pair::<true, _>(iter, count, m, pred_mode, plan)
        }
    }
}

fn finish_oct_normal(
    oct_bits: u8,
    pred_mode: u8,
    raw_x: &DecodedU16s<'_>,
    raw_y: &DecodedU16s<'_>,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let m = (1i32 << (oct_bits - 1)) - 1;
    let w = 2 * m + 1;
    let max_z = (2 * m) as u32;
    let inv_m = 1.0f32 / (m as f32);

    if pred_mode == OCT_PRED_DELTA {
        let mut out = vec![0u8; count * 12];
        let mut bx = [0i16; 128];
        let mut by = [0i16; 128];
        let mut px = 0i16;
        let mut py = 0i16;
        let mut max_seen = 0u16;
        let mut offset = 0usize;
        while offset < count {
            let len = (count - offset).min(128);
            fill_oct_delta_chunk(raw_x, offset, &mut px, m, w, &mut max_seen, &mut bx[..len]);
            fill_oct_delta_chunk(raw_y, offset, &mut py, m, w, &mut max_seen, &mut by[..len]);
            oct_decode_unit_batch(
                &bx[..len],
                &by[..len],
                inv_m,
                &mut out[offset * 12..(offset + len) * 12],
            );
            offset += len;
        }
        if u32::from(max_seen) > max_z {
            return Err("oct range");
        }
        return Ok(out);
    }

    let plan = pred_plan.ok_or("no pred plan")?;
    let q = unwrap_oct_plan_to_pairs(raw_x, raw_y, count, m, max_z, pred_mode, plan)?;

    let mut out = vec![0u8; count * 12];
    #[cfg(feature = "simd")]
    {
        crate::simd::oct_decode_unit_pairs(&q, inv_m, &mut out);
    }
    #[cfg(not(feature = "simd"))]
    {
        for (&[xq, yq], dst) in q.iter().zip(out.chunks_exact_mut(12)) {
            let (x, y, z) = oct_decode_unit_one(i32::from(xq), i32::from(yq), inv_m);
            dst[0..4].copy_from_slice(&x.to_le_bytes());
            dst[4..8].copy_from_slice(&y.to_le_bytes());
            dst[8..12].copy_from_slice(&z.to_le_bytes());
        }
    }
    Ok(out)
}

fn finish_oct_normal_quantized(
    oct_bits: u8,
    pred_mode: u8,
    raw_x: &DecodedU16s<'_>,
    raw_y: &DecodedU16s<'_>,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<QuantizedAttrData, &'static str> {
    let m = (1i32 << (oct_bits - 1)) - 1;
    let w = 2 * m + 1;
    let max_z = (2 * m) as u32;
    let inv_m = 1.0f32 / (m as f32);

    if pred_mode == OCT_PRED_DELTA {
        let mut qx = vec![0i16; count];
        let mut qy = vec![0i16; count];
        let mut px = 0i16;
        let mut py = 0i16;
        let mut max_seen = 0u16;
        fill_oct_delta_chunk(raw_x, 0, &mut px, m, w, &mut max_seen, &mut qx);
        fill_oct_delta_chunk(raw_y, 0, &mut py, m, w, &mut max_seen, &mut qy);
        if u32::from(max_seen) > max_z {
            return Err("oct range");
        }
        return Ok(QuantizedAttrData::OctNormal { qx, qy, inv_m });
    }

    let plan = pred_plan.ok_or("no pred plan")?;
    let q = unwrap_oct_plan_to_pairs(raw_x, raw_y, count, m, max_z, pred_mode, plan)?;
    let mut qx = Vec::with_capacity(count);
    let mut qy = Vec::with_capacity(count);
    for [x, y] in q {
        qx.push(x);
        qy.push(y);
    }
    Ok(QuantizedAttrData::OctNormal { qx, qy, inv_m })
}

fn decode_oct_normal(
    payload: &[u8],
    count: usize,
    pred_plan: Option<&PredPlan>,
    allow_par: bool,
) -> Result<Vec<u8>, &'static str> {
    if payload.len() >= 2
        && payload[1] != OCT_PRED_DELTA
        && payload[1] <= OCT_PRED_PARALLELOGRAM
        && pred_plan.is_none()
    {
        return Err("no pred plan");
    }
    let (oct_bits, pred_mode, raw_x, raw_y) = prepare_oct_normal(payload, count, allow_par)?;
    finish_oct_normal(oct_bits, pred_mode, &raw_x, &raw_y, count, pred_plan)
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
                        let pred = if op.has_neighbor() {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst() as usize];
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
                        let pred = if op.has_neighbor() {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst() as usize];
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
                        let pred = if op.has_neighbor() {
                            vals[op.a as usize]
                        } else {
                            last
                        };
                        let cur = vals[op.dst() as usize];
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

fn finish_int_delta_u8_n<const N: usize>(
    raws: &[Option<DecodedU16s<'_>>; 4],
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let mut out = vec![0u8; count * N];
    let mut iters: [Option<RawU16Iter<'_>>; 4] = [None, None, None, None];
    for c in 0..N {
        iters[c] = Some(raw_u16_iter(raws[c].as_ref().unwrap()));
    }

    if let Some(plan) = pred_plan {
        let mut last = [0u8; N];
        for op in &plan.ops {
            let a = op.a as usize;
            let dst = op.dst() as usize;
            if a.max(dst) >= count {
                return cold_err("pred plan range");
            }
            let mut pred = last;
            if op.has_neighbor() {
                let a_off = a * N;
                pred.copy_from_slice(&out[a_off..a_off + N]);
            }
            let mut cur = [0u8; N];
            for c in 0..N {
                let z = iters[c].as_mut().unwrap().next().unwrap();
                if z > 255 {
                    return Err("int8 residual");
                }
                let d = unzigzag_u32(u32::from(z)) as i8;
                cur[c] = pred[c].wrapping_add(d as u8);
            }
            let d_off = dst * N;
            out[d_off..d_off + N].copy_from_slice(&cur);
            last = cur;
        }
    } else {
        let mut prev = [0u8; N];
        for dst in out.chunks_exact_mut(N) {
            for c in 0..N {
                let z = iters[c].as_mut().unwrap().next().unwrap();
                if z > 255 {
                    return Err("int8 residual");
                }
                let d = unzigzag_u32(u32::from(z)) as i8;
                let cur = prev[c].wrapping_add(d as u8);
                dst[c] = cur;
                prev[c] = cur;
            }
        }
    }
    Ok(out)
}

fn finish_int_delta_u8(
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    match ncomp {
        4 => {
            if let (
                Some(DecodedU16s::Lane1(a0)),
                Some(DecodedU16s::Lane1(b0)),
                Some(DecodedU16s::Lane1(c0)),
                Some(DecodedU16s::Lane1(d0)),
            ) = (&raws[0], &raws[1], &raws[2], &raws[3])
            {
                let mut out = vec![0u8; count * 4];
                let (s0, s1, s2, s3) = (a0.as_slice(), b0.as_slice(), c0.as_slice(), d0.as_slice());
                if let Some(plan) = pred_plan {
                    #[cfg(feature = "simd")]
                    {
                        // Byte planes are intrinsically in range. Decode complete tuples
                        // before following the dependent vertex references.
                        let planes = [s0, s1, s2, s3];

                        let mut last = [0u8; 4];
                        let mut deltas = [[0u8; 4]; 256];
                        for (block, ops) in plan.ops.chunks(256).enumerate() {
                            let chunk = &mut deltas[..ops.len()];
                            crate::simd::unzigzag4(planes.map(|p| &p[block * 256..]), chunk);
                            for (op, delta) in ops.iter().zip(chunk) {
                                let a = op.a as usize;
                                let dst = op.dst() as usize;
                                if a.max(dst) >= count {
                                    return cold_err("pred plan range");
                                }
                                if op.has_neighbor() {
                                    last.copy_from_slice(&out[a * 4..a * 4 + 4]);
                                }
                                for c in 0..4 {
                                    last[c] = last[c].wrapping_add(delta[c]);
                                }
                                out[dst * 4..dst * 4 + 4].copy_from_slice(&last);
                            }
                        }
                    }
                    #[cfg(not(feature = "simd"))]
                    {
                        let mut last = [0u8; 4];
                        for (op, (((&z0, &z1), &z2), &z3)) in plan
                            .ops
                            .iter()
                            .zip(s0.iter().zip(s1.iter()).zip(s2.iter()).zip(s3.iter()))
                        {
                            let a_idx = op.a as usize;
                            let d_idx = op.dst() as usize;
                            if a_idx.max(d_idx) >= count {
                                return cold_err("pred plan range");
                            }
                            let pred = if op.has_neighbor() {
                                let a = a_idx * 4;
                                [out[a], out[a + 1], out[a + 2], out[a + 3]]
                            } else {
                                last
                            };
                            let cur = [
                                pred[0].wrapping_add((unzigzag_u32(u32::from(z0)) as i8) as u8),
                                pred[1].wrapping_add((unzigzag_u32(u32::from(z1)) as i8) as u8),
                                pred[2].wrapping_add((unzigzag_u32(u32::from(z2)) as i8) as u8),
                                pred[3].wrapping_add((unzigzag_u32(u32::from(z3)) as i8) as u8),
                            ];
                            let d = d_idx * 4;
                            out[d..d + 4].copy_from_slice(&cur);
                            last = cur;
                        }
                    }
                } else {
                    let mut prev = [0u8; 4];
                    for (dst, (((&z0, &z1), &z2), &z3)) in out
                        .chunks_exact_mut(4)
                        .zip(s0.iter().zip(s1.iter()).zip(s2.iter()).zip(s3.iter()))
                    {
                        prev[0] = prev[0].wrapping_add((unzigzag_u32(u32::from(z0)) as i8) as u8);
                        prev[1] = prev[1].wrapping_add((unzigzag_u32(u32::from(z1)) as i8) as u8);
                        prev[2] = prev[2].wrapping_add((unzigzag_u32(u32::from(z2)) as i8) as u8);
                        prev[3] = prev[3].wrapping_add((unzigzag_u32(u32::from(z3)) as i8) as u8);
                        dst.copy_from_slice(&prev);
                    }
                }
                return Ok(out);
            }
            finish_int_delta_u8_n::<4>(raws, count, pred_plan)
        }
        3 => finish_int_delta_u8_n::<3>(raws, count, pred_plan),
        2 => finish_int_delta_u8_n::<2>(raws, count, pred_plan),
        _ => finish_int_delta_u8_n::<1>(raws, count, pred_plan),
    }
}

fn finish_int_delta_u16_n<const N: usize>(
    raws: &[Option<DecodedU16s<'_>>; 4],
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let mut iters: [Option<RawU16Iter<'_>>; 4] = [None, None, None, None];
    for c in 0..N {
        iters[c] = Some(raw_u16_iter(raws[c].as_ref().unwrap()));
    }
    let mut out = vec![0u8; count * N * 2];
    if let Some(plan) = pred_plan {
        let mut last = [0u16; N];
        for op in &plan.ops {
            let a = op.a as usize;
            let dst = op.dst() as usize;
            if a.max(dst) >= count {
                return cold_err("pred plan range");
            }
            let mut pred = last;
            if op.has_neighbor() {
                let a_off = a * (N * 2);
                for c in 0..N {
                    pred[c] = u16::from_le_bytes([out[a_off + c * 2], out[a_off + c * 2 + 1]]);
                }
            }
            let d_off = dst * (N * 2);
            let mut cur = [0u16; N];
            for c in 0..N {
                let z = iters[c].as_mut().unwrap().next().unwrap();
                let d = unzigzag_u16_lossy(z);
                cur[c] = pred[c].wrapping_add(d);
                out[d_off + c * 2..d_off + c * 2 + 2].copy_from_slice(&cur[c].to_le_bytes());
            }
            last = cur;
        }
    } else {
        let mut prev = [0u16; N];
        for dst in out.chunks_exact_mut(N * 2) {
            for c in 0..N {
                let z = iters[c].as_mut().unwrap().next().unwrap();
                let d = unzigzag_u16_lossy(z);
                prev[c] = prev[c].wrapping_add(d);
                dst[c * 2..c * 2 + 2].copy_from_slice(&prev[c].to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn finish_int_delta_u16(
    raws: &[Option<DecodedU16s<'_>>; 4],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    match ncomp {
        4 => finish_int_delta_u16_n::<4>(raws, count, pred_plan),
        3 => finish_int_delta_u16_n::<3>(raws, count, pred_plan),
        2 => finish_int_delta_u16_n::<2>(raws, count, pred_plan),
        _ => finish_int_delta_u16_n::<1>(raws, count, pred_plan),
    }
}

fn finish_int_delta_u32_n<const N: usize>(
    raws: &[Option<Vec<u32>>; 4],
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let mut out = vec![0u8; count * N * 4];
    if let Some(plan) = pred_plan {
        let mut last = [0u32; N];
        for (k, op) in plan.ops.iter().enumerate() {
            let a = op.a as usize;
            let dst = op.dst() as usize;
            if a.max(dst) >= count {
                return cold_err("pred plan range");
            }
            let mut pred = last;
            if op.has_neighbor() {
                let a_off = a * (N * 4);
                for c in 0..N {
                    pred[c] = u32::from_le_bytes(
                        out[a_off + c * 4..a_off + c * 4 + 4].try_into().unwrap(),
                    );
                }
            }
            let d_off = dst * (N * 4);
            let mut cur = [0u32; N];
            for c in 0..N {
                let z = raws[c].as_ref().unwrap()[k];
                let d = unzigzag_u32(z) as u32;
                cur[c] = pred[c].wrapping_add(d);
                out[d_off + c * 4..d_off + c * 4 + 4].copy_from_slice(&cur[c].to_le_bytes());
            }
            last = cur;
        }
    } else {
        let mut prev = [0u32; N];
        for (k, dst) in out.chunks_exact_mut(N * 4).enumerate() {
            for c in 0..N {
                let z = raws[c].as_ref().unwrap()[k];
                let d = unzigzag_u32(z) as u32;
                prev[c] = prev[c].wrapping_add(d);
                dst[c * 4..c * 4 + 4].copy_from_slice(&prev[c].to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn finish_int_delta_u32(
    raws: &[Option<Vec<u32>>; 4],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    match ncomp {
        4 => finish_int_delta_u32_n::<4>(raws, count, pred_plan),
        3 => finish_int_delta_u32_n::<3>(raws, count, pred_plan),
        2 => finish_int_delta_u32_n::<2>(raws, count, pred_plan),
        _ => finish_int_delta_u32_n::<1>(raws, count, pred_plan),
    }
}

fn decode_int_delta(
    payload: &[u8],
    comp_type: u32,
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
    allow_par: bool,
) -> Result<Vec<u8>, &'static str> {
    let mut i = 0usize;
    match comp_type {
        5120 | 5121 => {
            let mut raws: [Option<DecodedU16s<'_>>; 4] = [None, None, None, None];
            for slot in raws.iter_mut().take(ncomp) {
                *slot = Some(decode_u16s_raw_at_with_par(
                    payload, &mut i, count, allow_par,
                )?);
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            finish_int_delta_u8(&raws, ncomp, count, pred_plan)
        }
        5122 | 5123 => {
            let mut raws: [Option<DecodedU16s<'_>>; 4] = [None, None, None, None];
            for slot in raws.iter_mut().take(ncomp) {
                *slot = Some(decode_u16s_raw_at_with_par(
                    payload, &mut i, count, allow_par,
                )?);
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            finish_int_delta_u16(&raws, ncomp, count, pred_plan)
        }
        5125 => {
            let mut raws: [Option<Vec<u32>>; 4] = [None, None, None, None];
            for slot in raws.iter_mut().take(ncomp) {
                *slot = Some(decode_u32s_at_with_par(payload, &mut i, count, allow_par)?);
            }
            if i != payload.len() {
                return Err("int attr trailing");
            }
            finish_int_delta_u32(&raws, ncomp, count, pred_plan)
        }
        _ => Err("ctype"),
    }
}

pub(crate) enum PreparedAttr<'a> {
    Empty,
    Quant {
        hdr: QuantHeader,
        raws: [Option<DecodedU16s<'a>>; 4],
        ncomp: usize,
        decorr: bool,
        uses_plan: bool,
    },
    Oct {
        oct_bits: u8,
        pred_mode: u8,
        raw_x: DecodedU16s<'a>,
        raw_y: DecodedU16s<'a>,
    },
    Palette {
        #[cfg(any(feature = "parallel", feature = "std"))]
        ncomp: usize,
        pal_len: usize,
        pal_f32_bytes: Vec<u8>,
        cmds: LaneBuf<'a>,
        miss_u16s: Vec<u16>,
    },
    IntDeltaU8 {
        ncomp: usize,
        raws: [Option<DecodedU16s<'a>>; 4],
    },
    IntDeltaU16 {
        ncomp: usize,
        raws: [Option<DecodedU16s<'a>>; 4],
    },
    IntDeltaU32 {
        ncomp: usize,
        raws: [Option<Vec<u32>>; 4],
    },
    IntRaw(Vec<u8>),
}

/// Phase-1 attribute decode: validates headers and runs entropy decode only
/// (deferring all prediction unwrap, dequantization, octahedral decode, and
/// palette gather to Phase 2).
pub(crate) fn prepare_attr_decode_with_par<'a>(
    codec: u8,
    payload: &'a [u8],
    comp_type: u32,
    ncomp: u8,
    count: u32,
    allow_par: bool,
) -> Result<PreparedAttr<'a>, &'static str> {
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
    let expect_bytes = total_elems.checked_mul(csize).ok_or("attr overflow")?;

    match codec {
        ATTR_EMPTY => {
            if count_u != 0 || !payload.is_empty() {
                return Err("attr empty");
            }
            Ok(PreparedAttr::Empty)
        }
        ATTR_QUANT16_PARALLELOGRAM => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            let (hdr, raws) = prepare_quant_channels(payload, ncomp_u, count_u, allow_par)?;
            Ok(PreparedAttr::Quant {
                hdr,
                raws,
                ncomp: ncomp_u,
                decorr: false,
                uses_plan: true,
            })
        }
        ATTR_QUANT16_DELTA => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            let (hdr, raws) = prepare_quant_channels(payload, ncomp_u, count_u, allow_par)?;
            Ok(PreparedAttr::Quant {
                hdr,
                raws,
                ncomp: ncomp_u,
                decorr: false,
                uses_plan: false,
            })
        }
        ATTR_QUANT16_PARA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            let (hdr, raws) = prepare_quant_channels(payload, ncomp_u, count_u, allow_par)?;
            Ok(PreparedAttr::Quant {
                hdr,
                raws,
                ncomp: ncomp_u,
                decorr: true,
                uses_plan: true,
            })
        }
        ATTR_QUANT16_DELTA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            let (hdr, raws) = prepare_quant_channels(payload, ncomp_u, count_u, allow_par)?;
            Ok(PreparedAttr::Quant {
                hdr,
                raws,
                ncomp: ncomp_u,
                decorr: true,
                uses_plan: false,
            })
        }
        ATTR_OCT_NORMAL => {
            if comp_type != 5126 || ncomp_u != 3 || count_u == 0 {
                return Err("attr codec");
            }
            let (oct_bits, pred_mode, raw_x, raw_y) =
                prepare_oct_normal(payload, count_u, allow_par)?;
            Ok(PreparedAttr::Oct {
                oct_bits,
                pred_mode,
                raw_x,
                raw_y,
            })
        }
        ATTR_QUANT16_PALETTE => {
            if comp_type != 5126 || ncomp_u < 2 || count_u == 0 {
                return Err("attr codec");
            }
            let p = prepare_quant_palette(payload, ncomp_u, count_u, allow_par)?;
            Ok(PreparedAttr::Palette {
                #[cfg(any(feature = "parallel", feature = "std"))]
                ncomp: ncomp_u,
                pal_len: p.pal_len,
                pal_f32_bytes: p.pal_f32_bytes,
                cmds: p.cmds,
                miss_u16s: p.miss_u16s,
            })
        }
        ATTR_INT_DELTA => {
            if comp_type == 5126 || count_u == 0 {
                return Err("attr codec");
            }
            let mut i = 0usize;
            match comp_type {
                5120 | 5121 => {
                    let mut raws: [Option<DecodedU16s<'a>>; 4] = [None, None, None, None];
                    for slot in raws.iter_mut().take(ncomp_u) {
                        *slot = Some(decode_u16s_raw_at_with_par(
                            payload, &mut i, count_u, allow_par,
                        )?);
                    }
                    if i != payload.len() {
                        return Err("int attr trailing");
                    }
                    Ok(PreparedAttr::IntDeltaU8 {
                        ncomp: ncomp_u,
                        raws,
                    })
                }
                5122 | 5123 => {
                    let mut raws: [Option<DecodedU16s<'a>>; 4] = [None, None, None, None];
                    for slot in raws.iter_mut().take(ncomp_u) {
                        *slot = Some(decode_u16s_raw_at_with_par(
                            payload, &mut i, count_u, allow_par,
                        )?);
                    }
                    if i != payload.len() {
                        return Err("int attr trailing");
                    }
                    Ok(PreparedAttr::IntDeltaU16 {
                        ncomp: ncomp_u,
                        raws,
                    })
                }
                5125 => {
                    let mut raws: [Option<Vec<u32>>; 4] = [None, None, None, None];
                    for slot in raws.iter_mut().take(ncomp_u) {
                        *slot = Some(decode_u32s_at_with_par(
                            payload, &mut i, count_u, allow_par,
                        )?);
                    }
                    if i != payload.len() {
                        return Err("int attr trailing");
                    }
                    Ok(PreparedAttr::IntDeltaU32 {
                        ncomp: ncomp_u,
                        raws,
                    })
                }
                _ => Err("ctype"),
            }
        }
        ATTR_INT_RAW => {
            if comp_type == 5126 || count_u == 0 {
                return Err("attr codec");
            }
            Ok(PreparedAttr::IntRaw(decode_int_raw(
                payload,
                expect_bytes,
                allow_par,
            )?))
        }
        _ => Err("attr codec"),
    }
}

#[cfg(any(feature = "parallel", feature = "std"))]
pub(crate) fn finish_attr_decode(
    prepared: PreparedAttr<'_>,
    count: u32,
    pred_plan: Option<&PredPlan>,
    allow_inner_par: bool,
) -> Result<Vec<u8>, &'static str> {
    let count_u = count as usize;
    if let Some(plan) = pred_plan {
        if plan.ops.len() != count_u {
            return Err("pred plan len");
        }
    }
    match prepared {
        PreparedAttr::Empty => Ok(Vec::new()),
        PreparedAttr::Quant {
            hdr,
            raws,
            ncomp,
            decorr,
            uses_plan,
        } => {
            if uses_plan {
                let plan = pred_plan.ok_or("no pred plan")?;
                finish_quant_plan(&hdr, &raws, ncomp, count_u, plan, decorr)
            } else {
                finish_quant_delta(&hdr, &raws, ncomp, count_u, decorr)
            }
        }
        PreparedAttr::Oct {
            oct_bits,
            pred_mode,
            raw_x,
            raw_y,
        } => finish_oct_normal(oct_bits, pred_mode, &raw_x, &raw_y, count_u, pred_plan),
        PreparedAttr::Palette {
            ncomp,
            pal_len,
            pal_f32_bytes,
            cmds,
            miss_u16s,
        } => finish_quant_palette(
            ncomp,
            count_u,
            pal_len,
            &pal_f32_bytes,
            cmds.as_slice(),
            &miss_u16s,
            pred_plan,
            allow_inner_par,
        ),
        PreparedAttr::IntDeltaU8 { ncomp, raws } => {
            finish_int_delta_u8(&raws, ncomp, count_u, pred_plan)
        }
        PreparedAttr::IntDeltaU16 { ncomp, raws } => {
            finish_int_delta_u16(&raws, ncomp, count_u, pred_plan)
        }
        PreparedAttr::IntDeltaU32 { ncomp, raws } => {
            finish_int_delta_u32(&raws, ncomp, count_u, pred_plan)
        }
        PreparedAttr::IntRaw(bytes) => Ok(bytes),
    }
}

pub(crate) fn finish_attr_decode_quantized(
    prepared: PreparedAttr<'_>,
    count: u32,
    pred_plan: Option<&PredPlan>,
) -> Result<QuantizedAttrData, &'static str> {
    let count_u = count as usize;
    if let Some(plan) = pred_plan {
        if plan.ops.len() != count_u {
            return Err("pred plan len");
        }
    }
    match prepared {
        PreparedAttr::Empty => Ok(QuantizedAttrData::RawBytes(Vec::new())),
        PreparedAttr::Quant {
            hdr,
            raws,
            ncomp,
            decorr,
            uses_plan,
        } => {
            if uses_plan {
                let plan = pred_plan.ok_or("no pred plan")?;
                finish_quant_plan_quantized(&hdr, &raws, ncomp, count_u, plan, decorr)
            } else {
                finish_quant_delta_quantized(&hdr, &raws, ncomp, count_u, decorr)
            }
        }
        PreparedAttr::Oct {
            oct_bits,
            pred_mode,
            raw_x,
            raw_y,
        } => finish_oct_normal_quantized(oct_bits, pred_mode, &raw_x, &raw_y, count_u, pred_plan),
        PreparedAttr::Palette {
            #[cfg(any(feature = "parallel", feature = "std"))]
                ncomp: _,
            pal_len,
            pal_f32_bytes,
            cmds,
            miss_u16s,
        } => {
            let cmds_slice = cmds.as_slice();
            let ids = if let Some(plan) = pred_plan {
                decode_palette_ids_plan(count_u, pal_len, cmds_slice, &miss_u16s, plan)?
            } else {
                let mut ids = vec![0u16; count_u];
                let mut fifo = PalFifo::new();
                let mut last_id = 0u16;
                let mut miss_i = 0usize;
                let pal_len_u16 = pal_len as u16;
                for (dst, &cmd) in ids.iter_mut().zip(cmds_slice.iter()) {
                    let id = if cmd == 0 {
                        last_id
                    } else {
                        fifo.step_nonzero(cmd, last_id, &miss_u16s, &mut miss_i, pal_len_u16)?
                    };
                    *dst = id;
                    last_id = id;
                }
                if miss_i != miss_u16s.len() {
                    return Err("pal miss trailing");
                }
                ids
            };
            let palette = f32s(&pal_f32_bytes)?;
            Ok(QuantizedAttrData::PaletteF32 { ids, palette })
        }
        PreparedAttr::IntDeltaU8 { ncomp, raws } => Ok(QuantizedAttrData::RawBytes(
            finish_int_delta_u8(&raws, ncomp, count_u, pred_plan)?,
        )),
        PreparedAttr::IntDeltaU16 { ncomp, raws } => Ok(QuantizedAttrData::RawBytes(
            finish_int_delta_u16(&raws, ncomp, count_u, pred_plan)?,
        )),
        PreparedAttr::IntDeltaU32 { ncomp, raws } => Ok(QuantizedAttrData::RawBytes(
            finish_int_delta_u32(&raws, ncomp, count_u, pred_plan)?,
        )),
        PreparedAttr::IntRaw(bytes) => Ok(QuantizedAttrData::RawBytes(bytes)),
    }
}

pub(crate) fn decode_attr_quantized_with_par(
    codec: u8,
    payload: &[u8],
    comp_type: u32,
    ncomp: u8,
    count: u32,
    pred_plan: Option<&PredPlan>,
    allow_par: bool,
) -> Result<QuantizedAttrData, &'static str> {
    if codec == ATTR_OCT_NORMAL
        && payload.len() >= 2
        && payload[1] != OCT_PRED_DELTA
        && payload[1] <= OCT_PRED_PARALLELOGRAM
        && pred_plan.is_none()
    {
        return Err("no pred plan");
    }
    let prep = prepare_attr_decode_with_par(codec, payload, comp_type, ncomp, count, allow_par)?;
    finish_attr_decode_quantized(prep, count, pred_plan)
}

fn encode_int_raw(bytes: &[u8], recoil: RecoilConfig) -> Vec<u8> {
    if bytes.len() >= 64 && bytes.len() <= MAX_ELEMS {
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

fn decode_int_raw(
    payload: &[u8],
    raw_len: usize,
    allow_par: bool,
) -> Result<Vec<u8>, &'static str> {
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
        1 => {
            if allow_par {
                decode_rans_recoil(&payload[1..], raw_len)
            } else {
                decode_rans_recoil_serial(&payload[1..], raw_len)
            }
        }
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
            assert_eq!(
                encode_attr_with_options(&attr, None, &opts).unwrap_err(),
                "pos bits"
            );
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
            max_err <= 1e-5,
            "fast_rsqrt_nostd max error {max_err:.3e} exceeded 1e-5"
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
                let dec_bytes = decode_attr(
                    ATTR_QUANT16_PALETTE,
                    &pay,
                    5126,
                    ncomp as u8,
                    count as u32,
                    p,
                )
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

    #[test]
    fn quant_and_oct_delta_chunks_match_scalar_across_lengths_and_extreme_wraps() {
        // 1. Quant delta chunk parity across quant_bits 12..=16 and lengths 0..=260.
        for quant_bits in 12..=16u8 {
            let mask = quant_max(quant_bits) as u16;
            let full_u16 = quant_bits == 16;
            for len in [
                0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 257, 260,
            ] {
                let zs: Vec<u16> = (0..len)
                    .map(|k| ((k.wrapping_mul(977).wrapping_add(19)) as u16) & mask)
                    .collect();
                let lo: Vec<u8> = zs.iter().map(|&z| z as u8).collect();
                let hi: Vec<u8> = zs.iter().map(|&z| (z >> 8) as u8).collect();
                let raw_vec = DecodedU16s::Vec(zs.clone());
                let raw_l2 = DecodedU16s::Lane2(LaneBuf::Raw(&lo), LaneBuf::Raw(&hi));

                let mut exp = vec![0u16; len];
                let mut exp_prev = 0x1234u16 & mask;
                let mut exp_or = 0u16;
                for (dst, &z) in exp.iter_mut().zip(zs.iter()) {
                    exp_or |= z;
                    exp_prev = exp_prev.wrapping_add(unzigzag_u32(u32::from(z)) as u16) & mask;
                    *dst = exp_prev;
                }

                for raw in [&raw_vec, &raw_l2] {
                    let mut got = vec![0u16; len];
                    let mut prev = 0x1234u16 & mask;
                    let mut z_or = 0u16;
                    fill_quant_delta_chunk(raw, 0, &mut prev, mask, full_u16, &mut z_or, &mut got);
                    assert_eq!(got, exp, "quant_delta bits={quant_bits} len={len}");
                    assert_eq!(
                        prev, exp_prev,
                        "quant_delta prev bits={quant_bits} len={len}"
                    );
                    if !full_u16 {
                        assert_eq!(z_or, exp_or);
                    }
                }
            }
        }

        // 2. Oct delta chunk parity across oct8/oct10/oct12 and extreme +m/-m wrap sequences.
        for oct_bits in [8u8, 10, 12] {
            let m = (1i32 << (oct_bits - 1)) - 1;
            let w = 2 * m + 1;
            let max_z = (2 * m) as u16;
            for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 128, 257, 260] {
                for pat in 0..3usize {
                    let zs: Vec<u16> = (0..len)
                        .map(|k| match pat {
                            0 => max_z,                   // constant -m wrap stress
                            1 => max_z.saturating_sub(1), // constant +m wrap stress
                            _ => ((k.wrapping_mul(313) + 17) as u16) % (max_z + 1),
                        })
                        .collect();
                    let lo: Vec<u8> = zs.iter().map(|&z| z as u8).collect();
                    let hi: Vec<u8> = zs.iter().map(|&z| (z >> 8) as u8).collect();
                    let raw_vec = DecodedU16s::Vec(zs.clone());
                    let raw_l2 = DecodedU16s::Lane2(LaneBuf::Raw(&lo), LaneBuf::Raw(&hi));

                    let init_prev = (m / 2) as i16;
                    let mut exp = vec![0i16; len];
                    let mut exp_prev = init_prev;
                    let mut exp_max = 0u16;
                    for (dst, &z) in exp.iter_mut().zip(zs.iter()) {
                        if z > exp_max {
                            exp_max = z;
                        }
                        exp_prev = oct_unwrap_add_unchecked(exp_prev, z, m, w);
                        *dst = exp_prev;
                    }

                    for raw in [&raw_vec, &raw_l2] {
                        let mut got = vec![0i16; len];
                        let mut prev = init_prev;
                        let mut max_seen = 0u16;
                        fill_oct_delta_chunk(raw, 0, &mut prev, m, w, &mut max_seen, &mut got);
                        assert_eq!(got, exp, "oct_delta bits={oct_bits} len={len} pat={pat}");
                        assert_eq!(prev, exp_prev);
                        assert_eq!(max_seen, exp_max);
                    }
                }
            }
        }
    }

    #[test]
    fn gather_palette_fixed_parallel_matches_serial() {
        let pal_len = 137usize;
        let count = 40_003usize; // > 32_768 and non-multiple of 16_384 and 4
        let ids: Vec<u16> = (0..count)
            .map(|k| ((k.wrapping_mul(73).wrapping_add(11)) % pal_len) as u16)
            .collect();
        for stride in [8usize, 12, 16] {
            let pal_bytes: Vec<u8> = (0..pal_len * stride)
                .map(|b| (b.wrapping_mul(29).wrapping_add(7) & 0xFF) as u8)
                .collect();
            let (serial, parallel) = match stride {
                8 => (
                    gather_palette_fixed::<8>(&pal_bytes, &ids, pal_len, false),
                    gather_palette_fixed::<8>(&pal_bytes, &ids, pal_len, true),
                ),
                12 => (
                    gather_palette_fixed::<12>(&pal_bytes, &ids, pal_len, false),
                    gather_palette_fixed::<12>(&pal_bytes, &ids, pal_len, true),
                ),
                _ => (
                    gather_palette_fixed::<16>(&pal_bytes, &ids, pal_len, false),
                    gather_palette_fixed::<16>(&pal_bytes, &ids, pal_len, true),
                ),
            };
            assert_eq!(parallel, serial, "gather_palette_fixed stride={stride}");
        }
    }

    #[test]
    fn oct10_quantize_deterministic_across_std_and_nostd() {
        // Direction (5, 3, 5) normalized had an exact tie-break between (196, 118) and
        // (197, 118) when std used `1.0 / x.sqrt()` vs no_std 3-step NR.
        let len = libm_sqrt(5.0 * 5.0 + 3.0 * 3.0 + 5.0 * 5.0);
        let (nx, ny, nz) = (5.0 / len, 3.0 / len, 5.0 / len);
        let (qx, qy) = quantize_oct_precise(nx, ny, nz, 511, 511.0, 1.0 / 511.0);
        assert_eq!((qx, qy), (196, 118));
    }

    #[test]
    fn int_delta_u8_rejects_residuals_over_255() {
        let mut payload = Vec::new();
        encode_u16s_with_recoil(&[0u16, 256u16, 1u16], &mut payload, RecoilConfig::auto());
        assert_eq!(
            decode_attr(ATTR_INT_DELTA, &payload, 5121, 1, 3, None).unwrap_err(),
            "int8 residual"
        );
        let plan = crate::index_codec::build_pred_plan(&[0, 1, 2], 3).unwrap();
        assert_eq!(
            decode_attr(ATTR_INT_DELTA, &payload, 5121, 1, 3, Some(&plan)).unwrap_err(),
            "int8 residual"
        );
    }
}
