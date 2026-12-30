//! Fast-path mesh codec: 16-bit quantization, delta/zigzag, packed integers,
//! then one concatenated LZ77 + rANS blob.

use crate::bits::{
    bitpack_encode, read_u16_le, read_u32_le, unzigzag_u32, vbyte_encode, write_u16_le,
    write_u32_le, zigzag_i32,
};
use crate::glb::{f32s, u32s_from_indices, AttrStream, GlbMesh, PrimMesh};
use crate::lz;
use alloc::string::String;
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
        let payload = pack_quant_index_payload(&prim.indices, prim.index_comp_type)?;
        write_u32_le(&mut out, payload.len() as u32);
        cat.extend_from_slice(&payload);
    }
    let packed = lz::compress_rans(&cat);
    write_u32_le(&mut out, packed.len() as u32);
    out.extend_from_slice(&packed);
    Ok(out)
}

fn pack_quant_attr_payload(attr: &AttrStream) -> Result<Vec<u8>, &'static str> {
    let blob = encode_quant_attr(attr)?;
    // encode_quant_attr writes mins/maxs + tag + compressed blob. The concat
    // path stores mins/maxs + tag + uncompressed packed integers, then LZ once.
    let ncomp = attr.ncomp as usize;
    let mut i = ncomp * 8;
    if blob.len() < i + 1 + 4 {
        return Err("fast attr");
    }
    let tag = blob[i];
    i += 1;
    let plen = read_u32_le(&blob, &mut i)? as usize;
    if i + plen != blob.len() {
        return Err("fast attr blob");
    }
    let data = lz::decompress(&blob[i..])?;
    let mut out = Vec::with_capacity(ncomp * 8 + 1 + data.len());
    out.extend_from_slice(&blob[..ncomp * 8]);
    out.push(tag);
    out.extend_from_slice(&data);
    Ok(out)
}

fn pack_quant_index_payload(raw: &[u8], comp_type: u32) -> Result<Vec<u8>, &'static str> {
    let blob = encode_quant_indices(raw, comp_type)?;
    if blob.len() < 5 {
        return Err("fast idx");
    }
    let tag = blob[0];
    let mut i = 1usize;
    let plen = read_u32_le(&blob, &mut i)? as usize;
    if i + plen != blob.len() {
        return Err("fast idx blob");
    }
    let data = lz::decompress(&blob[i..])?;
    let mut out = Vec::with_capacity(1 + data.len());
    out.push(tag);
    out.extend_from_slice(&data);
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
    let mut i = 6;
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
            if i + nlen + 1 + 4 + 4 > bytes.len() {
                return Err("attr hdr");
            }
            i += nlen + 1 + 4 + 4;
        }
        if i + 4 > bytes.len() {
            return Err("idx len");
        }
        i += 4;
    }
    let plen = read_u32_le(bytes, &mut i)? as usize;
    if i + plen != bytes.len() {
        return Err("concat");
    }
    Ok(&bytes[i..])
}

fn decode_concat(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let packed = concat_blob(bytes)?;
    let cat = lz::decompress(packed)?;
    let mut i = 6;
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
            if i + nlen + 1 + 4 + 4 > bytes.len() {
                return Err("attr hdr");
            }
            let name = String::from_utf8(bytes[i..i + nlen].to_vec()).map_err(|_| "name utf8")?;
            i += nlen;
            let ncomp = bytes[i];
            i += 1;
            let count = read_u32_le(bytes, &mut i)?;
            let plen = read_u32_le(bytes, &mut i)? as usize;
            if cat_i + plen > cat.len() {
                return Err("attr cat");
            }
            let payload = &cat[cat_i..cat_i + plen];
            cat_i += plen;
            let raw = decode_attr_payload(payload, ncomp, count)?;
            attrs.push(AttrStream {
                name,
                ncomp,
                count,
                bytes: raw,
            });
        }
        let plen = read_u32_le(bytes, &mut i)? as usize;
        if cat_i + plen > cat.len() {
            return Err("idx cat");
        }
        let payload = &cat[cat_i..cat_i + plen];
        cat_i += plen;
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
    let ncomp_u = ncomp as usize;
    if payload.len() < ncomp_u * 8 + 1 {
        return Err("attr payload");
    }
    let mut mins = Vec::with_capacity(ncomp_u);
    let mut maxs = Vec::with_capacity(ncomp_u);
    let mut i = 0usize;
    for _ in 0..ncomp_u {
        mins.push(f32::from_le_bytes(payload[i..i + 4].try_into().unwrap()));
        i += 4;
        maxs.push(f32::from_le_bytes(payload[i..i + 4].try_into().unwrap()));
        i += 4;
    }
    let tag = payload[i];
    i += 1;
    reconstruct_quant_attr(&payload[i..], &mins, &maxs, ncomp_u, count as usize, tag)
}

fn decode_index_payload(
    payload: &[u8],
    comp_type: u32,
    count: u32,
) -> Result<Vec<u8>, &'static str> {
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

fn libm_sqrt(x: f32) -> f32 {
    // Newton iteration; no_std without a libm crate.
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = if x > 1.0 { x } else { 1.0 };
    for _ in 0..20 {
        g = 0.5 * (g + x / g);
    }
    g
}

fn encode_quant_attr(attr: &AttrStream) -> Result<Vec<u8>, &'static str> {
    let vals = f32s(&attr.bytes)?;
    let ncomp = attr.ncomp as usize;
    let count = attr.count as usize;
    let mut mins = vec_f32(ncomp, 0.0);
    let mut maxs = vec_f32(ncomp, 0.0);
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
    let mut q = Vec::with_capacity(count * ncomp);
    for i in 0..count {
        for c in 0..ncomp {
            q.push(quantize(vals[i * ncomp + c], mins[c], maxs[c]));
        }
    }
    let mut out = Vec::new();
    for c in 0..ncomp {
        out.extend_from_slice(&mins[c].to_le_bytes());
        out.extend_from_slice(&maxs[c].to_le_bytes());
    }
    // delta/zigzag per channel, then choose vbyte vs bitpack vs raw u16 by LZ size.
    let mut zz = Vec::with_capacity(q.len());
    let mut prev = vec_u16(ncomp, 0);
    for i in 0..count {
        for c in 0..ncomp {
            let v = q[i * ncomp + c];
            let d = v as i32 - prev[c] as i32;
            zz.push(zigzag_i32(d));
            prev[c] = v;
        }
    }
    let mut raw16 = Vec::new();
    for &v in &q {
        write_u16_le(&mut raw16, v);
    }
    let mut vb = Vec::new();
    vbyte_encode(&zz, &mut vb);
    let mut bp = Vec::new();
    bitpack_encode(&zz, &mut bp);
    let mut best_tag = 0u8;
    let mut best = lz::compress_rans(&raw16);
    let cand_vb = lz::compress_rans(&vb);
    let cand_bp = lz::compress_rans(&bp);
    if cand_vb.len() < best.len() {
        best_tag = 1;
        best = cand_vb;
    }
    if cand_bp.len() < best.len() {
        best_tag = 2;
        best = cand_bp;
    }
    out.push(best_tag);
    write_u32_le(&mut out, best.len() as u32);
    out.extend_from_slice(&best);
    Ok(out)
}

fn reconstruct_quant_attr(
    data: &[u8],
    mins: &[f32],
    maxs: &[f32],
    ncomp: usize,
    count: usize,
    tag: u8,
) -> Result<Vec<u8>, &'static str> {
    let nbytes = count * ncomp * 4;
    let mut out = Vec::with_capacity(nbytes);
    unsafe {
        out.set_len(nbytes);
    }
    let mut o = 0usize;
    match tag {
        0 => {
            if data.len() != count * ncomp * 2 {
                return Err("q16 len");
            }
            let mut j = 0usize;
            for _ in 0..count {
                for c in 0..ncomp {
                    let q = read_u16_le(data, &mut j)?;
                    put_f32(&mut out, &mut o, dequantize(q, mins[c], maxs[c]));
                }
            }
        }
        1 => {
            let mut i = 0usize;
            if ncomp == 3 {
                let mut px = 0u16;
                let mut py = 0u16;
                let mut pz = 0u16;
                for _ in 0..count {
                    let zx = read_vbyte_fast(data, &mut i)?;
                    let zy = read_vbyte_fast(data, &mut i)?;
                    let zz = read_vbyte_fast(data, &mut i)?;
                    px = (px as i32 + unzigzag_u32(zx)) as u16;
                    py = (py as i32 + unzigzag_u32(zy)) as u16;
                    pz = (pz as i32 + unzigzag_u32(zz)) as u16;
                    put_f32(&mut out, &mut o, dequantize(px, mins[0], maxs[0]));
                    put_f32(&mut out, &mut o, dequantize(py, mins[1], maxs[1]));
                    put_f32(&mut out, &mut o, dequantize(pz, mins[2], maxs[2]));
                }
            } else {
                let mut prev = vec_u16(ncomp, 0);
                for _ in 0..count {
                    for c in 0..ncomp {
                        let z = read_vbyte_fast(data, &mut i)?;
                        let q = (prev[c] as i32 + unzigzag_u32(z)) as u16;
                        prev[c] = q;
                        put_f32(&mut out, &mut o, dequantize(q, mins[c], maxs[c]));
                    }
                }
            }
            if i != data.len() {
                return Err("vbyte trailing");
            }
        }
        2 => {
            if data.is_empty() {
                return Err("bitpack empty");
            }
            let bits = data[0];
            if bits == 0 || bits > 32 {
                return Err("bitpack bits");
            }
            let mask = if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            };
            let mut acc = 0u64;
            let mut nb = 0u8;
            let mut i = 1usize;
            let mut prev = vec_u16(ncomp, 0);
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
                    let q = (prev[c] as i32 + unzigzag_u32(z)) as u16;
                    prev[c] = q;
                    put_f32(&mut out, &mut o, dequantize(q, mins[c], maxs[c]));
                }
            }
        }
        _ => return Err("quant tag"),
    }
    Ok(out)
}

fn put_f32(out: &mut [u8], o: &mut usize, v: f32) {
    let b = v.to_le_bytes();
    unsafe {
        *out.get_unchecked_mut(*o) = b[0];
        *out.get_unchecked_mut(*o + 1) = b[1];
        *out.get_unchecked_mut(*o + 2) = b[2];
        *out.get_unchecked_mut(*o + 3) = b[3];
    }
    *o += 4;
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

fn encode_quant_indices(raw: &[u8], comp_type: u32) -> Result<Vec<u8>, &'static str> {
    let ids = u32s_from_indices(raw, comp_type)?;
    let zz = zigzag_delta_u32(&ids);
    let mut vb = Vec::new();
    vbyte_encode(&zz, &mut vb);
    let mut bp = Vec::new();
    bitpack_encode(&zz, &mut bp);
    let a = lz::compress_rans(raw);
    let b = lz::compress_rans(&vb);
    let c = lz::compress_rans(&bp);
    let (tag, best) = if b.len() <= a.len() && b.len() <= c.len() {
        (1u8, b)
    } else if c.len() <= a.len() {
        (2u8, c)
    } else {
        (0u8, a)
    };
    let mut out = Vec::new();
    out.push(tag);
    write_u32_le(&mut out, best.len() as u32);
    out.extend_from_slice(&best);
    Ok(out)
}

fn reconstruct_indices(
    data: &[u8],
    tag: u8,
    comp_type: u32,
    count: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(count * 4);
    let mut prev = 0i32;
    match tag {
        1 => {
            let mut i = 0usize;
            for _ in 0..count {
                let z = read_vbyte_fast(data, &mut i)?;
                let v = (prev + unzigzag_u32(z)) as u32;
                prev = v as i32;
                push_index(&mut out, v, comp_type)?;
            }
            if i != data.len() {
                return Err("vbyte trailing");
            }
        }
        2 => {
            if data.is_empty() {
                return Err("bitpack empty");
            }
            let bits = data[0];
            if bits == 0 || bits > 32 {
                return Err("bitpack bits");
            }
            let mask = if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            };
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
                let v = (prev + unzigzag_u32(z)) as u32;
                prev = v as i32;
                push_index(&mut out, v, comp_type)?;
            }
        }
        _ => return Err("idx tag"),
    }
    Ok(out)
}

fn push_index(out: &mut Vec<u8>, v: u32, comp_type: u32) -> Result<(), &'static str> {
    match comp_type {
        5125 => {
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        5123 => {
            out.extend_from_slice(&(v as u16).to_le_bytes());
            Ok(())
        }
        _ => Err("ict"),
    }
}

fn zigzag_delta_u32(ids: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut prev = 0i32;
    for &v in ids {
        let d = v as i32 - prev;
        out.push(zigzag_i32(d));
        prev = v as i32;
    }
    out
}

fn restore_indices(data: &[u8], comp_type: u32, count: u32) -> Result<Vec<u8>, &'static str> {
    let expect = match comp_type {
        5125 => count as usize * 4,
        5123 => count as usize * 2,
        _ => return Err("ict"),
    };
    if data.len() != expect {
        return Err("idx raw len");
    }
    Ok(data.to_vec())
}

fn quantize(v: f32, mn: f32, mx: f32) -> u16 {
    let span = mx - mn;
    if span == 0.0 {
        return 0;
    }
    let t = ((v - mn) / span) * 65535.0;
    let r = round_f32(t);
    if r <= 0.0 {
        0
    } else if r >= 65535.0 {
        65535
    } else {
        r as u16
    }
}

fn dequantize(q: u16, mn: f32, mx: f32) -> f32 {
    let span = mx - mn;
    if span == 0.0 {
        mn
    } else {
        mn + (q as f32) * span / 65535.0
    }
}

fn round_f32(x: f32) -> f32 {
    if x >= 0.0 {
        (x + 0.5) as i32 as f32
    } else {
        (x - 0.5) as i32 as f32
    }
}

fn vec_u16(n: usize, v: u16) -> Vec<u16> {
    let mut o = Vec::with_capacity(n);
    o.resize(n, v);
    o
}

fn vec_f32(n: usize, v: f32) -> Vec<f32> {
    let mut o = Vec::with_capacity(n);
    o.resize(n, v);
    o
}
