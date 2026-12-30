//! Fast-path mesh codec: 16-bit quantization, delta/zigzag, packed integers,
//! then one concatenated LZ77 + rANS blob.

use crate::bits::{
    bitpack_encode, read_u16_le, read_u32_le, unzigzag_u32, vbyte_encode, write_u16_le,
    write_u32_le, zigzag_i32,
};
use crate::glb::{f32s, u32s_from_indices, AttrStream, GlbMesh, PrimMesh};
use crate::lz;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Public wire magic. Decoder accepts only this format.
pub const MAGIC: &[u8; 4] = b"SMP1";
pub const VERSION: u8 = 2;
/// Default codec: 16-bit attribute quantization, concatenated packed streams.
pub const MODE_QUANT16: u8 = 1;

#[derive(Clone, Debug)]
pub struct DecodedMesh {
    pub prims: Vec<PrimMesh>,
}

#[derive(Clone, Debug, Default)]
pub struct QuantError {
    pub max_pos_m: f32,
    pub max_attr_abs: f32,
    pub counts_ok: bool,
    pub indices_ok: bool,
}

pub fn encode(mesh: &GlbMesh) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(MODE_QUANT16);
    write_u32_le(&mut out, mesh.prims.len() as u32);
    let mut cat = Vec::new();
    for prim in &mesh.prims {
        if prim.mode > 6 {
            return Err("mode");
        }
        if prim.attrs.len() > 255 {
            return Err("nattr");
        }
        write_u32_le(&mut out, prim.vertex_count);
        write_u32_le(&mut out, prim.index_count);
        write_u32_le(&mut out, prim.index_comp_type);
        write_u32_le(&mut out, prim.mode);
        out.push(prim.attrs.len() as u8);
        for attr in &prim.attrs {
            let name = attr.name.as_bytes();
            if name.len() > 255 {
                return Err("name");
            }
            out.push(name.len() as u8);
            out.extend_from_slice(name);
            out.push(attr.ncomp);
            write_u32_le(&mut out, attr.count);
            let payload = pack_quant_attr_payload(attr)?;
            write_u32_le(&mut out, payload.len() as u32);
            cat.extend_from_slice(&payload);
        }
        let payload =
            pack_quant_index_payload(&prim.indices, prim.index_comp_type, prim.index_count)?;
        write_u32_le(&mut out, payload.len() as u32);
        cat.extend_from_slice(&payload);
    }
    let packed = lz::compress_rans(&cat);
    write_u32_le(&mut out, packed.len() as u32);
    out.extend_from_slice(&packed);
    Ok(out)
}

fn pack_quant_attr_payload(attr: &AttrStream) -> Result<Vec<u8>, &'static str> {
    if attr.ncomp == 0 || attr.ncomp > 4 {
        return Err("ncomp");
    }
    let ncomp = attr.ncomp as usize;
    let count = attr.count as usize;
    let total_elems = count.checked_mul(ncomp).ok_or("attr overflow")?;
    let expect_bytes = total_elems.checked_mul(4).ok_or("attr overflow")?;
    if attr.bytes.len() != expect_bytes {
        return Err("attr bytes");
    }
    if count == 0 {
        let mut out = Vec::with_capacity(ncomp * 8 + 1);
        for _ in 0..ncomp {
            out.extend_from_slice(&0.0f32.to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
        out.push(0u8);
        return Ok(out);
    }

    let vals = f32s(&attr.bytes)?;
    for &v in &vals {
        if !v.is_finite() {
            return Err("non-finite attr");
        }
    }

    let mut mins = vec![0.0f32; ncomp];
    let mut maxs = vec![0.0f32; ncomp];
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

    let mut q = Vec::with_capacity(total_elems);
    for i in 0..count {
        for c in 0..ncomp {
            q.push(quantize(vals[i * ncomp + c], mins[c], maxs[c]));
        }
    }

    // Delta/zigzag per channel, then pick the most compact integer packing directly.
    let mut zz = Vec::with_capacity(q.len());
    let mut prev = vec![0u16; ncomp];
    for i in 0..count {
        for c in 0..ncomp {
            let v = q[i * ncomp + c];
            let d = (v as i32).wrapping_sub(prev[c] as i32);
            zz.push(zigzag_i32(d));
            prev[c] = v;
        }
    }

    let mut raw16 = Vec::with_capacity(q.len() * 2);
    for &v in &q {
        write_u16_le(&mut raw16, v);
    }
    let mut vb = Vec::new();
    vbyte_encode(&zz, &mut vb);
    let mut bp = Vec::new();
    bitpack_encode(&zz, &mut bp);

    let (tag, data) = if vb.len() <= raw16.len() && vb.len() <= bp.len() {
        (1u8, vb)
    } else if bp.len() < raw16.len() {
        (2u8, bp)
    } else {
        (0u8, raw16)
    };

    let mut out = Vec::with_capacity(ncomp * 8 + 1 + data.len());
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    out.push(tag);
    out.extend_from_slice(&data);
    Ok(out)
}

fn pack_quant_index_payload(
    raw: &[u8],
    comp_type: u32,
    count: u32,
) -> Result<Vec<u8>, &'static str> {
    if count == 0 {
        if !raw.is_empty() {
            return Err("idx bytes");
        }
        if comp_type != 0 && !matches!(comp_type, 5121 | 5123 | 5125) {
            return Err("ict");
        }
        return Ok(Vec::new());
    }
    let width = index_comp_width(comp_type)?;
    let expect = (count as usize)
        .checked_mul(width)
        .ok_or("idx overflow")?;
    if raw.len() != expect {
        return Err("idx bytes");
    }

    let ids = u32s_from_indices(raw, comp_type)?;
    let zz = zigzag_delta_u32(&ids);
    let mut vb = Vec::new();
    vbyte_encode(&zz, &mut vb);
    let mut bp = Vec::new();
    bitpack_encode(&zz, &mut bp);

    let (tag, data): (u8, &[u8]) = if vb.len() <= raw.len() && vb.len() <= bp.len() {
        (1, &vb)
    } else if bp.len() < raw.len() {
        (2, &bp)
    } else {
        (0, raw)
    };

    let mut out = Vec::with_capacity(1 + data.len());
    out.push(tag);
    out.extend_from_slice(data);
    Ok(out)
}

pub fn decode(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    if bytes.len() < 10 || &bytes[0..4] != MAGIC {
        return Err("magic");
    }
    if bytes[4] != VERSION {
        return Err("version");
    }
    if bytes[5] != MODE_QUANT16 {
        return Err("mode");
    }
    decode_concat(bytes)
}

fn concat_blob(bytes: &[u8]) -> Result<&[u8], &'static str> {
    let mut i = 6usize;
    let nprims = read_u32_le(bytes, &mut i)? as usize;
    for _ in 0..nprims {
        let _ = read_u32_le(bytes, &mut i)?;
        let _ = read_u32_le(bytes, &mut i)?;
        let _ = read_u32_le(bytes, &mut i)?;
        let mode = read_u32_le(bytes, &mut i)?;
        if mode > 6 {
            return Err("mode");
        }
        if i >= bytes.len() {
            return Err("nattr");
        }
        let nattr = bytes[i] as usize;
        i += 1;
        for _ in 0..nattr {
            if i >= bytes.len() {
                return Err("namelen");
            }
            let nlen = bytes[i] as usize;
            i += 1;
            let next = i
                .checked_add(nlen)
                .and_then(|v| v.checked_add(1 + 4 + 4))
                .ok_or("attr hdr")?;
            if next > bytes.len() {
                return Err("attr hdr");
            }
            i = next;
        }
        let next = i.checked_add(4).ok_or("idx len")?;
        if next > bytes.len() {
            return Err("idx len");
        }
        i = next;
    }
    let plen = read_u32_le(bytes, &mut i)? as usize;
    if i.checked_add(plen) != Some(bytes.len()) {
        return Err("concat");
    }
    Ok(&bytes[i..])
}

fn decode_concat(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let packed = concat_blob(bytes)?;
    let cat = lz::decompress(packed)?;
    let mut i = 6usize;
    let nprims = read_u32_le(bytes, &mut i)? as usize;
    let mut cat_i = 0usize;
    let mut prims = Vec::with_capacity(nprims);
    for _ in 0..nprims {
        let vertex_count = read_u32_le(bytes, &mut i)?;
        let index_count = read_u32_le(bytes, &mut i)?;
        let index_comp_type = read_u32_le(bytes, &mut i)?;
        let mode = read_u32_le(bytes, &mut i)?;
        if mode > 6 {
            return Err("mode");
        }
        if i >= bytes.len() {
            return Err("nattr");
        }
        let nattr = bytes[i] as usize;
        i += 1;
        let mut attrs = Vec::with_capacity(nattr);
        for _ in 0..nattr {
            if i >= bytes.len() {
                return Err("namelen");
            }
            let nlen = bytes[i] as usize;
            i += 1;
            let hdr_end = i
                .checked_add(nlen)
                .and_then(|v| v.checked_add(1 + 4 + 4))
                .ok_or("attr hdr")?;
            if hdr_end > bytes.len() {
                return Err("attr hdr");
            }
            let name_end = i + nlen;
            let name =
                String::from_utf8(bytes[i..name_end].to_vec()).map_err(|_| "name utf8")?;
            i = name_end;
            let ncomp = bytes[i];
            i += 1;
            if ncomp == 0 || ncomp > 4 {
                return Err("ncomp");
            }
            let count = read_u32_le(bytes, &mut i)?;
            let plen = read_u32_le(bytes, &mut i)? as usize;
            let cat_end = cat_i.checked_add(plen).ok_or("attr cat")?;
            if cat_end > cat.len() {
                return Err("attr cat");
            }
            let payload = &cat[cat_i..cat_end];
            cat_i = cat_end;
            let raw = decode_attr_payload(payload, ncomp, count)?;
            attrs.push(AttrStream {
                name,
                ncomp,
                count,
                bytes: raw,
            });
        }
        let plen = read_u32_le(bytes, &mut i)? as usize;
        let cat_end = cat_i.checked_add(plen).ok_or("idx cat")?;
        if cat_end > cat.len() {
            return Err("idx cat");
        }
        let payload = &cat[cat_i..cat_end];
        cat_i = cat_end;
        let indices = decode_index_payload(payload, index_comp_type, index_count)?;
        prims.push(PrimMesh {
            vertex_count,
            index_count,
            index_comp_type,
            mode,
            attrs,
            indices,
        });
    }
    if cat_i != cat.len() {
        return Err("cat trailing");
    }
    Ok(DecodedMesh { prims })
}

fn decode_attr_payload(payload: &[u8], ncomp: u8, count: u32) -> Result<Vec<u8>, &'static str> {
    if ncomp == 0 || ncomp > 4 {
        return Err("ncomp");
    }
    let ncomp_u = ncomp as usize;
    let hdr_len = ncomp_u
        .checked_mul(8)
        .and_then(|v| v.checked_add(1))
        .ok_or("attr payload")?;
    if payload.len() < hdr_len {
        return Err("attr payload");
    }
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    let mut i = 0usize;
    for c in 0..ncomp_u {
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
    let tag = payload[i];
    i += 1;
    reconstruct_quant_attr(
        &payload[i..],
        &mins[..ncomp_u],
        &maxs[..ncomp_u],
        ncomp_u,
        count as usize,
        tag,
    )
}

fn decode_index_payload(
    payload: &[u8],
    comp_type: u32,
    count: u32,
) -> Result<Vec<u8>, &'static str> {
    if count == 0 {
        if comp_type != 0 && !matches!(comp_type, 5121 | 5123 | 5125) {
            return Err("ict");
        }
        if !payload.is_empty() {
            return Err("idx payload");
        }
        return Ok(Vec::new());
    }
    if payload.is_empty() {
        return Err("idx payload");
    }
    let tag = payload[0];
    let data = &payload[1..];
    if tag == 0 {
        return restore_indices(data, comp_type, count);
    }
    reconstruct_indices(data, tag, comp_type, count as usize)
}

pub fn compare_quant(orig: &GlbMesh, decoded: &DecodedMesh) -> Result<QuantError, &'static str> {
    let mut err = QuantError {
        counts_ok: true,
        indices_ok: true,
        ..QuantError::default()
    };
    if orig.prims.len() != decoded.prims.len() {
        err.counts_ok = false;
        return Ok(err);
    }
    for (a, b) in orig.prims.iter().zip(decoded.prims.iter()) {
        if a.vertex_count != b.vertex_count
            || a.index_count != b.index_count
            || a.attrs.len() != b.attrs.len()
        {
            err.counts_ok = false;
        }
        if a.indices != b.indices {
            err.indices_ok = false;
        }
        for (x, y) in a.attrs.iter().zip(b.attrs.iter()) {
            if x.name != y.name || x.ncomp != y.ncomp || x.count != y.count {
                err.counts_ok = false;
                continue;
            }
            let fa = f32s(&x.bytes)?;
            let fb = f32s(&y.bytes)?;
            if fa.len() != fb.len() {
                err.counts_ok = false;
                continue;
            }
            if x.name == "POSITION" && x.ncomp == 3 {
                let n = x.count as usize;
                for i in 0..n {
                    let dx = fa[i * 3] - fb[i * 3];
                    let dy = fa[i * 3 + 1] - fb[i * 3 + 1];
                    let dz = fa[i * 3 + 2] - fb[i * 3 + 2];
                    let e = libm_sqrt(dx * dx + dy * dy + dz * dz);
                    if e > err.max_pos_m {
                        err.max_pos_m = e;
                    }
                }
            }
            for i in 0..fa.len() {
                let d = (fa[i] - fb[i]).abs();
                if d > err.max_attr_abs {
                    err.max_attr_abs = d;
                }
            }
        }
    }
    Ok(err)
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

fn bitpack_expected_len(total_elems: usize, bits: u8) -> Result<usize, &'static str> {
    let total_bits = (total_elems as u64)
        .checked_mul(bits as u64)
        .ok_or("bitpack overflow")?;
    let payload_bytes = usize::try_from(total_bits.div_ceil(8)).map_err(|_| "bitpack overflow")?;
    1usize.checked_add(payload_bytes).ok_or("bitpack overflow")
}

fn reconstruct_quant_attr(
    data: &[u8],
    mins: &[f32],
    maxs: &[f32],
    ncomp: usize,
    count: usize,
    tag: u8,
) -> Result<Vec<u8>, &'static str> {
    let total_elems = count.checked_mul(ncomp).ok_or("attr overflow")?;
    let nbytes = total_elems.checked_mul(4).ok_or("attr overflow")?;
    match tag {
        0 => {
            let expect = total_elems.checked_mul(2).ok_or("q16 len")?;
            if data.len() != expect {
                return Err("q16 len");
            }
            let mut out = Vec::with_capacity(nbytes);
            let mut j = 0usize;
            for _ in 0..count {
                for c in 0..ncomp {
                    let q = read_u16_le(data, &mut j)?;
                    out.extend_from_slice(&dequantize(q, mins[c], maxs[c]).to_le_bytes());
                }
            }
            Ok(out)
        }
        1 => {
            // Every vbyte element consumes at least 1 byte.
            if total_elems > data.len() {
                return Err("vbyte eof");
            }
            let mut out = Vec::with_capacity(nbytes);
            let mut i = 0usize;
            if ncomp == 3 {
                let mut px = 0u16;
                let mut py = 0u16;
                let mut pz = 0u16;
                for _ in 0..count {
                    let zx = read_vbyte_fast(data, &mut i)?;
                    let zy = read_vbyte_fast(data, &mut i)?;
                    let zz = read_vbyte_fast(data, &mut i)?;
                    px = (px as i32).wrapping_add(unzigzag_u32(zx)) as u16;
                    py = (py as i32).wrapping_add(unzigzag_u32(zy)) as u16;
                    pz = (pz as i32).wrapping_add(unzigzag_u32(zz)) as u16;
                    out.extend_from_slice(&dequantize(px, mins[0], maxs[0]).to_le_bytes());
                    out.extend_from_slice(&dequantize(py, mins[1], maxs[1]).to_le_bytes());
                    out.extend_from_slice(&dequantize(pz, mins[2], maxs[2]).to_le_bytes());
                }
            } else {
                let mut prev = [0u16; 4];
                for _ in 0..count {
                    for c in 0..ncomp {
                        let z = read_vbyte_fast(data, &mut i)?;
                        let q = (prev[c] as i32).wrapping_add(unzigzag_u32(z)) as u16;
                        prev[c] = q;
                        out.extend_from_slice(&dequantize(q, mins[c], maxs[c]).to_le_bytes());
                    }
                }
            }
            if i != data.len() {
                return Err("vbyte trailing");
            }
            Ok(out)
        }
        2 => {
            if data.is_empty() {
                return Err("bitpack empty");
            }
            let bits = data[0];
            if bits == 0 || bits > 32 {
                return Err("bitpack bits");
            }
            let expect_len = bitpack_expected_len(total_elems, bits)?;
            if data.len() != expect_len {
                return Err("bitpack len");
            }
            let mask = if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            };
            let mut out = Vec::with_capacity(nbytes);
            let mut acc = 0u64;
            let mut nb = 0u8;
            let mut i = 1usize;
            let mut prev = [0u16; 4];
            for _ in 0..count {
                for c in 0..ncomp {
                    while nb < bits {
                        if i >= data.len() {
                            return Err("bitpack eof");
                        }
                        acc |= (data[i] as u64) << nb;
                        i += 1;
                        nb += 8;
                    }
                    let z = (acc as u32) & mask;
                    acc >>= bits;
                    nb -= bits;
                    let q = (prev[c] as i32).wrapping_add(unzigzag_u32(z)) as u16;
                    prev[c] = q;
                    out.extend_from_slice(&dequantize(q, mins[c], maxs[c]).to_le_bytes());
                }
            }
            if i != data.len() {
                return Err("bitpack trailing");
            }
            Ok(out)
        }
        _ => Err("quant tag"),
    }
}

fn read_vbyte_fast(bytes: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    if *i >= bytes.len() {
        return Err("vbyte eof");
    }
    let b0 = bytes[*i];
    *i += 1;
    if b0 < 128 {
        return Ok(b0 as u32);
    }
    let mut v = (b0 & 0x7f) as u32;
    let mut shift = 7u32;
    loop {
        if *i >= bytes.len() {
            return Err("vbyte eof");
        }
        let b = bytes[*i];
        *i += 1;
        if shift == 28 && b >= 16 {
            return Err("vbyte overflow");
        }
        v |= ((b & 0x7f) as u32) << shift;
        if b < 128 {
            return Ok(v);
        }
        shift += 7;
        if shift > 28 {
            return Err("vbyte overflow");
        }
    }
}

fn index_comp_width(comp_type: u32) -> Result<usize, &'static str> {
    match comp_type {
        5121 => Ok(1),
        5123 => Ok(2),
        5125 => Ok(4),
        _ => Err("ict"),
    }
}

fn reconstruct_indices(
    data: &[u8],
    tag: u8,
    comp_type: u32,
    count: usize,
) -> Result<Vec<u8>, &'static str> {
    let width = index_comp_width(comp_type)?;
    let nbytes = count.checked_mul(width).ok_or("idx overflow")?;
    let mut prev = 0i32;
    match tag {
        1 => {
            if count > data.len() {
                return Err("vbyte eof");
            }
            let mut out = Vec::with_capacity(nbytes);
            let mut i = 0usize;
            for _ in 0..count {
                let z = read_vbyte_fast(data, &mut i)?;
                let v = prev.wrapping_add(unzigzag_u32(z)) as u32;
                prev = v as i32;
                push_index(&mut out, v, comp_type)?;
            }
            if i != data.len() {
                return Err("vbyte trailing");
            }
            Ok(out)
        }
        2 => {
            if data.is_empty() {
                return Err("bitpack empty");
            }
            let bits = data[0];
            if bits == 0 || bits > 32 {
                return Err("bitpack bits");
            }
            let expect_len = bitpack_expected_len(count, bits)?;
            if data.len() != expect_len {
                return Err("bitpack len");
            }
            let mask = if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            };
            let mut out = Vec::with_capacity(nbytes);
            let mut acc = 0u64;
            let mut nb = 0u8;
            let mut i = 1usize;
            for _ in 0..count {
                while nb < bits {
                    if i >= data.len() {
                        return Err("bitpack eof");
                    }
                    acc |= (data[i] as u64) << nb;
                    i += 1;
                    nb += 8;
                }
                let z = (acc as u32) & mask;
                acc >>= bits;
                nb -= bits;
                let v = prev.wrapping_add(unzigzag_u32(z)) as u32;
                prev = v as i32;
                push_index(&mut out, v, comp_type)?;
            }
            if i != data.len() {
                return Err("bitpack trailing");
            }
            Ok(out)
        }
        _ => Err("idx tag"),
    }
}

fn push_index(out: &mut Vec<u8>, v: u32, comp_type: u32) -> Result<(), &'static str> {
    match comp_type {
        5121 => {
            let b = u8::try_from(v).map_err(|_| "u8 idx overflow")?;
            out.push(b);
            Ok(())
        }
        5123 => {
            let s = u16::try_from(v).map_err(|_| "u16 idx overflow")?;
            out.extend_from_slice(&s.to_le_bytes());
            Ok(())
        }
        5125 => {
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        _ => Err("ict"),
    }
}

fn zigzag_delta_u32(ids: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut prev = 0i32;
    for &v in ids {
        let d = (v as i32).wrapping_sub(prev);
        out.push(zigzag_i32(d));
        prev = v as i32;
    }
    out
}

fn restore_indices(data: &[u8], comp_type: u32, count: u32) -> Result<Vec<u8>, &'static str> {
    let width = index_comp_width(comp_type)?;
    let expect = (count as usize)
        .checked_mul(width)
        .ok_or("idx overflow")?;
    if data.len() != expect {
        return Err("idx raw len");
    }
    Ok(data.to_vec())
}

fn quantize(v: f32, mn: f32, mx: f32) -> u16 {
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

fn dequantize(q: u16, mn: f32, mx: f32) -> f32 {
    let span = (mx as f64) - (mn as f64);
    if span <= 0.0 || !span.is_finite() {
        mn
    } else {
        ((mn as f64) + (q as f64) * span / 65535.0) as f32
    }
}
