//! SMP3 attribute codecs: SoA 16-bit quantization with parallelogram/delta
//! prediction, reversible channel decorrelation, quantized tuple palette with
//! neighbor/MTF-FIFO coding, 10-bit octahedral unit normals, and lossless
//! integer attributes.

use crate::glb::{comp_type_size, f32s, AttrStream};
use crate::index_codec::PredPlan;
use crate::int_codec::{
    decode_u16s_at, decode_u32s_at, encode_u16s, encode_u32s, read_u16_le, read_u32_le,
    unzigzag_u32, write_u16_le, write_u32_le, zigzag_i32, MAX_ELEMS,
};
use crate::rans::{decode_rans4, encode_rans4};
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

const DEFAULT_OCT_BITS: u8 = 10;
const MAX_PALETTE: usize = 16384;

pub fn encode_attr(
    attr: &AttrStream,
    pred_plan: Option<&PredPlan>,
) -> Result<(u8, Vec<u8>), &'static str> {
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
                encode_oct_normal(&vals, count, DEFAULT_OCT_BITS, pred_plan),
            ));
        }
        return Ok(encode_best_quant16(&attr.name, &vals, ncomp, count, pred_plan));
    }

    // Lossless integer attributes (5120..=5125).
    let delta = encode_int_delta(&attr.bytes, attr.comp_type, ncomp, count, pred_plan)?;
    let raw = encode_int_raw(&attr.bytes);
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
            decode_quant16_channels(payload, ncomp_u, count_u, Some(plan), false)
        }
        ATTR_QUANT16_DELTA => {
            if comp_type != 5126 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant16_channels(payload, ncomp_u, count_u, None, false)
        }
        ATTR_QUANT16_PARA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            let plan = pred_plan.ok_or("no pred plan")?;
            if plan.ops.len() != count_u {
                return Err("pred plan len");
            }
            decode_quant16_channels(payload, ncomp_u, count_u, Some(plan), true)
        }
        ATTR_QUANT16_DELTA_DECORR => {
            if comp_type != 5126 || ncomp_u < 3 || count_u == 0 {
                return Err("attr codec");
            }
            decode_quant16_channels(payload, ncomp_u, count_u, None, true)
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
            decode_quant16_palette(payload, ncomp_u, count_u, pred_plan)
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

fn quantize_u16(v: f32, mn: f32, mx: f32) -> u16 {
    let span = (mx as f64) - (mn as f64);
    if span <= 0.0 || !span.is_finite() {
        return 0;
    }
    let t = (((v as f64) - (mn as f64)) / span) * 65535.0;
    let r = (t + 0.5) as i64;
    if r <= 0 {
        0
    } else if r >= 65535 {
        65535
    } else {
        r as u16
    }
}

fn quantize_soa(
    vals: &[f32],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
) -> [Vec<u16>; 4] {
    let mut chans: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for c in 0..ncomp {
        let mn = mins[c];
        let mx = maxs[c];
        let mut q = Vec::with_capacity(count);
        for i in 0..count {
            q.push(quantize_u16(vals[i * ncomp + c], mn, mx));
        }
        chans[c] = q;
    }
    chans
}

fn decorrelate_rgb(chans: &[Vec<u16>; 4], ncomp: usize, count: usize) -> [Vec<u16>; 4] {
    let mut out: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    out[0] = chans[0].clone();
    let mut c1 = Vec::with_capacity(count);
    let mut c2 = Vec::with_capacity(count);
    for v in 0..count {
        let r = chans[0][v];
        c1.push(chans[1][v].wrapping_sub(r));
        c2.push(chans[2][v].wrapping_sub(r));
    }
    out[1] = c1;
    out[2] = c2;
    if ncomp == 4 {
        out[3] = chans[3].clone();
    }
    out
}

fn encode_best_quant16(
    name: &str,
    vals: &[f32],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> (u8, Vec<u8>) {
    let (mins, maxs) = channel_bounds(vals, ncomp, count);
    let chans = quantize_soa(vals, &mins, &maxs, ncomp, count);

    let (mut best_tag, mut best_payload) = if let Some(plan) = pred_plan {
        (
            ATTR_QUANT16_PARALLELOGRAM,
            encode_quant16_channels(&chans, &mins, &maxs, ncomp, count, Some(plan)),
        )
    } else {
        (
            ATTR_QUANT16_DELTA,
            encode_quant16_channels(&chans, &mins, &maxs, ncomp, count, None),
        )
    };

    let is_color = name.starts_with("COLOR");
    if is_color && pred_plan.is_some() {
        let cand = encode_quant16_channels(&chans, &mins, &maxs, ncomp, count, None);
        if cand.len() < best_payload.len() {
            best_tag = ATTR_QUANT16_DELTA;
            best_payload = cand;
        }
    }

    if ncomp >= 3 {
        let dec = decorrelate_rgb(&chans, ncomp, count);
        if let Some(plan) = pred_plan {
            let cand = encode_quant16_channels(&dec, &mins, &maxs, ncomp, count, Some(plan));
            if cand.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_PARA_DECORR;
                best_payload = cand;
            }
        }
        if pred_plan.is_none() || is_color {
            let cand = encode_quant16_channels(&dec, &mins, &maxs, ncomp, count, None);
            if cand.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_DELTA_DECORR;
                best_payload = cand;
            }
        }
    }

    if count >= 64 && ncomp >= 2 {
        if let Some(cand) = encode_quant16_palette(&chans, &mins, &maxs, ncomp, count, pred_plan) {
            if cand.len() < best_payload.len() {
                best_tag = ATTR_QUANT16_PALETTE;
                best_payload = cand;
            }
        }
    }

    (best_tag, best_payload)
}

fn encode_quant16_channels(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    plan: Option<&PredPlan>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(ncomp * 8 + count * ncomp);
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
                        .clamp(0, 65535) as u16,
                    2 => ((q[op.a as usize] as u32 + q[op.b as usize] as u32) >> 1) as u16,
                    1 => q[op.a as usize],
                    _ => last,
                };
                let cur = q[op.dst as usize];
                let d = cur.wrapping_sub(pred) as i16;
                zz.push(zigzag_i32(d as i32) as u16);
                last = cur;
            }
        } else {
            let mut prev = 0u16;
            for &cur in q {
                let d = cur.wrapping_sub(prev) as i16;
                zz.push(zigzag_i32(d as i32) as u16);
                prev = cur;
            }
        }
        encode_u16s(&zz, &mut out);
    }
    out
}

fn decode_quant16_channels(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    plan: Option<&PredPlan>,
    decorr: bool,
) -> Result<Vec<u8>, &'static str> {
    let (mins, maxs, mut i) = read_channel_bounds(payload, ncomp)?;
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
                        .clamp(0, 65535) as u16,
                    2 => ((q[op.a as usize] as u32 + q[op.b as usize] as u32) >> 1) as u16,
                    1 => q[op.a as usize],
                    _ => last,
                };
                let d = unzigzag_u32(z as u32) as i16;
                let cur = pred.wrapping_add(d as u16);
                q[op.dst as usize] = cur;
                last = cur;
            }
            *ch = q;
        } else {
            let mut q = Vec::with_capacity(count);
            let mut prev = 0u16;
            for &z in &zz {
                let d = unzigzag_u32(z as u32) as i16;
                let cur = prev.wrapping_add(d as u16);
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
            chans[1][v] = chans[1][v].wrapping_add(r);
            chans[2][v] = chans[2][v].wrapping_add(r);
        }
    }
    Ok(dequantize_interleave(&chans, &mins, &maxs, ncomp, count))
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
    decorr: bool,
) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut zz = Vec::with_capacity(pal_len);
    for c in 0..ncomp {
        zz.clear();
        let mut prev = 0u16;
        for i in 0..pal_len {
            let raw = pal_chans[c][i];
            let cur = if decorr && (c == 1 || c == 2) {
                raw.wrapping_sub(pal_chans[0][i])
            } else {
                raw
            };
            let d = cur.wrapping_sub(prev) as i16;
            zz.push(zigzag_i32(d as i32) as u16);
            prev = cur;
        }
        encode_u16s(&zz, &mut buf);
    }
    buf
}

fn encode_quant16_palette(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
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

    // Encode palette table (optionally with G-decorrelation for ncomp >= 3).
    let pal_raw = encode_palette_chans(&pal_chans, ncomp, pal_len, false);
    let (decorr_flag, pal_bytes) = if ncomp >= 3 {
        let pal_dec = encode_palette_chans(&pal_chans, ncomp, pal_len, true);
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
        let comp = encode_rans4(&cmds);
        if comp.len() < cmds.len() {
            (1u8, comp)
        } else {
            (0u8, cmds)
        }
    } else {
        (0u8, cmds)
    };

    let mut out = Vec::with_capacity(ncomp * 8 + 3 + pal_bytes.len() + 9 + cmd_comp.len());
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
    encode_u16s(&miss_u16s, &mut out);
    Some(out)
}

fn decode_quant16_palette(
    payload: &[u8],
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    let (mins, maxs, mut i) = read_channel_bounds(payload, ncomp)?;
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
            let d = unzigzag_u32(z as u32) as i16;
            let cur = prev.wrapping_add(d as u16);
            vals.push(cur);
            prev = cur;
        }
        *ch = vals;
    }
    if decorr_flag == 1 {
        for p in 0..pal_len {
            let r = pal_chans[0][p];
            pal_chans[1][p] = pal_chans[1][p].wrapping_add(r);
            pal_chans[2][p] = pal_chans[2][p].wrapping_add(r);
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
        1 => decode_rans4(&payload[i..cmd_end], count)?,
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
    let pal_f32_bytes = dequantize_interleave(&pal_chans, &mins, &maxs, ncomp, pal_len);
    let stride = ncomp * 4;
    let mut out = Vec::with_capacity(count * stride);
    for &id in &ids {
        let off = (id as usize) * stride;
        out.extend_from_slice(&pal_f32_bytes[off..off + stride]);
    }
    Ok(out)
}

fn read_channel_bounds(
    payload: &[u8],
    ncomp: usize,
) -> Result<([f32; 4], [f32; 4], usize), &'static str> {
    let hdr_len = ncomp.checked_mul(8).ok_or("attr payload")?;
    if payload.len() < hdr_len {
        return Err("attr payload");
    }
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    let mut i = 0usize;
    for c in 0..ncomp {
        let mn = f32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        i += 4;
        let mx = f32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        i += 4;
        if !mn.is_finite() || !mx.is_finite() {
            return Err("non-finite bounds");
        }
        mins[c] = mn;
        maxs[c] = mx;
    }
    Ok((mins, maxs, i))
}

fn dequantize_interleave(
    chans: &[Vec<u16>; 4],
    mins: &[f32; 4],
    maxs: &[f32; 4],
    ncomp: usize,
    count: usize,
) -> Vec<u8> {
    let mut scales = [0.0f32; 4];
    for c in 0..ncomp {
        let span = (maxs[c] as f64) - (mins[c] as f64);
        scales[c] = if span <= 0.0 || !span.is_finite() {
            0.0
        } else {
            (span / 65535.0) as f32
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

fn round_clamp_i16(v: f32, m: i16) -> i16 {
    let r = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    r.clamp(-(m as i32), m as i32) as i16
}

fn encode_oct_normal(
    vals: &[f32],
    count: usize,
    oct_bits: u8,
    pred_plan: Option<&PredPlan>,
) -> Vec<u8> {
    let m_i16 = ((1i32 << (oct_bits - 1)) - 1) as i16;
    let m_f32 = m_i16 as f32;
    let mut qx = Vec::with_capacity(count);
    let mut qy = Vec::with_capacity(count);
    for i in 0..count {
        let nx = vals[i * 3];
        let ny = vals[i * 3 + 1];
        let nz = vals[i * 3 + 2];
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
        qx.push(round_clamp_i16(px * m_f32, m_i16));
        qy.push(round_clamp_i16(py * m_f32, m_i16));
    }

    let mut out = Vec::with_capacity(1 + count * 2);
    out.push(oct_bits);
    let mut zz = Vec::with_capacity(count);
    for q in [&qx, &qy] {
        zz.clear();
        if let Some(plan) = pred_plan {
            let mut last = 0i16;
            for op in &plan.ops {
                let pred = if op.kind >= 1 { q[op.a as usize] } else { last };
                let cur = q[op.dst as usize];
                zz.push(zigzag_i32((cur as i32) - (pred as i32)) as u16);
                last = cur;
            }
        } else {
            let mut prev = 0i16;
            for &cur in q {
                zz.push(zigzag_i32((cur as i32) - (prev as i32)) as u16);
                prev = cur;
            }
        }
        encode_u16s(&zz, &mut out);
    }
    out
}

fn decode_oct_normal(
    payload: &[u8],
    count: usize,
    pred_plan: Option<&PredPlan>,
) -> Result<Vec<u8>, &'static str> {
    if payload.is_empty() {
        return Err("oct empty");
    }
    let oct_bits = payload[0];
    if !matches!(oct_bits, 8 | 10 | 12) {
        return Err("oct bits");
    }
    let m_i32 = (1i32 << (oct_bits - 1)) - 1;
    let inv_m = 1.0f32 / (m_i32 as f32);
    let mut i = 1usize;

    let mut chans = [Vec::new(), Vec::new()];
    for ch in &mut chans {
        let zz = decode_u16s_at(payload, &mut i, count)?;
        if let Some(plan) = pred_plan {
            let mut q = vec![0i16; count];
            let mut last = 0i16;
            for (op, &z) in plan.ops.iter().zip(zz.iter()) {
                let pred = if op.kind >= 1 { q[op.a as usize] } else { last };
                let val = (pred as i32)
                    .checked_add(unzigzag_u32(z as u32))
                    .ok_or("oct overflow")?;
                if val < -m_i32 || val > m_i32 {
                    return Err("oct range");
                }
                let cur = val as i16;
                q[op.dst as usize] = cur;
                last = cur;
            }
            *ch = q;
        } else {
            let mut q = Vec::with_capacity(count);
            let mut prev = 0i16;
            for &z in &zz {
                let val = (prev as i32)
                    .checked_add(unzigzag_u32(z as u32))
                    .ok_or("oct overflow")?;
                if val < -m_i32 || val > m_i32 {
                    return Err("oct range");
                }
                let cur = val as i16;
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
        let mut x = (qx[v] as f32) * inv_m;
        let mut y = (qy[v] as f32) * inv_m;
        let z = 1.0 - x.abs() - y.abs();
        if z < 0.0 {
            let ox = (1.0 - y.abs()) * sign_nz(x);
            let oy = (1.0 - x.abs()) * sign_nz(y);
            x = ox;
            y = oy;
        }
        let inv_len = 1.0 / libm_sqrt(x * x + y * y + z * z);
        out.extend_from_slice(&(x * inv_len).to_le_bytes());
        out.extend_from_slice(&(y * inv_len).to_le_bytes());
        out.extend_from_slice(&(z * inv_len).to_le_bytes());
    }
    Ok(out)
}

fn encode_int_delta(
    bytes: &[u8],
    comp_type: u32,
    ncomp: usize,
    count: usize,
    pred_plan: Option<&PredPlan>,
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
                encode_u16s(&zz, &mut out);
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
                encode_u16s(&zz, &mut out);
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
                encode_u32s(&zz, &mut out);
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

fn encode_int_raw(bytes: &[u8]) -> Vec<u8> {
    if bytes.len() >= 64 {
        let comp = encode_rans4(bytes);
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
        1 => decode_rans4(&payload[1..], raw_len),
        _ => Err("int raw codec"),
    }
}

pub(crate) fn libm_sqrt(x: f32) -> f32 {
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
