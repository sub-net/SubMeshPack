//! Rebuild a minimal glTF 2.0 GLB from decoded mesh primitives.
//!
//! Images, materials, skins, and node transforms are not stored by the codec
//! and are omitted. The result is still a valid GLB a normal loader can open.

use crate::codec::DecodedMesh;
use crate::glb::{f32s, AttrStream, PrimMesh};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

struct View {
    offset: usize,
    length: usize,
    target: u32,
}

struct Accessor {
    view: usize,
    component_type: u32,
    count: u32,
    ty: &'static str,
    min: Option<Vec<f32>>,
    max: Option<Vec<f32>>,
}

/// Serialize reconstructed primitives into a GLB container.
pub fn write_glb(mesh: &DecodedMesh) -> Result<Vec<u8>, &'static str> {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut prims_json = Vec::new();

    for prim in &mesh.prims {
        prims_json.push(write_primitive(prim, &mut bin, &mut views, &mut accessors)?);
    }

    let json = assemble_json(&prims_json, &views, &accessors, bin.len());
    Ok(wrap_glb(json.as_bytes(), &bin))
}

fn write_primitive(
    prim: &PrimMesh,
    bin: &mut Vec<u8>,
    views: &mut Vec<View>,
    accessors: &mut Vec<Accessor>,
) -> Result<String, &'static str> {
    if prim.mode > 6 {
        return Err("mode");
    }
    if prim.attrs.is_empty() {
        return Err("no attrs");
    }
    let mut attr_json = String::from("{");
    for (i, attr) in prim.attrs.iter().enumerate() {
        if i > 0 {
            attr_json.push(',');
        }
        let acc = push_attr(attr, bin, views, accessors)?;
        attr_json.push('"');
        attr_json.push_str(&escape_json(&attr.name));
        attr_json.push_str("\":");
        attr_json.push_str(&format!("{acc}"));
    }
    attr_json.push('}');

    if prim.index_count == 0 {
        if !prim.indices.is_empty() {
            return Err("idx bytes");
        }
        return Ok(format!(
            "{{\"attributes\":{attr_json},\"mode\":{}}}",
            prim.mode
        ));
    }

    let idx_acc = push_indices(prim, bin, views, accessors)?;
    Ok(format!(
        "{{\"attributes\":{attr_json},\"indices\":{idx_acc},\"mode\":{}}}",
        prim.mode
    ))
}

fn push_attr(
    attr: &AttrStream,
    bin: &mut Vec<u8>,
    views: &mut Vec<View>,
    accessors: &mut Vec<Accessor>,
) -> Result<usize, &'static str> {
    let ty = match attr.ncomp {
        1 => "SCALAR",
        2 => "VEC2",
        3 => "VEC3",
        4 => "VEC4",
        _ => return Err("ncomp"),
    };
    let expect = (attr.count as usize)
        .checked_mul(attr.ncomp as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or("attr bytes")?;
    if attr.bytes.len() != expect {
        return Err("attr bytes");
    }
    let (min, max) = component_bounds(&attr.bytes, attr.ncomp as usize, attr.count as usize)?;
    let view = append_view(bin, &attr.bytes, ARRAY_BUFFER, views);
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: 5126,
        count: attr.count,
        ty,
        min: Some(min),
        max: Some(max),
    });
    Ok(acc)
}

fn push_indices(
    prim: &PrimMesh,
    bin: &mut Vec<u8>,
    views: &mut Vec<View>,
    accessors: &mut Vec<Accessor>,
) -> Result<usize, &'static str> {
    let width = match prim.index_comp_type {
        5121 => 1usize,
        5123 => 2,
        5125 => 4,
        _ => return Err("ict"),
    };
    let expect = (prim.index_count as usize)
        .checked_mul(width)
        .ok_or("idx bytes")?;
    if prim.indices.len() != expect {
        return Err("idx bytes");
    }
    let view = append_view(bin, &prim.indices, ELEMENT_ARRAY_BUFFER, views);
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: prim.index_comp_type,
        count: prim.index_count,
        ty: "SCALAR",
        min: None,
        max: None,
    });
    Ok(acc)
}

fn append_view(bin: &mut Vec<u8>, bytes: &[u8], target: u32, views: &mut Vec<View>) -> usize {
    pad4(bin);
    let offset = bin.len();
    bin.extend_from_slice(bytes);
    let index = views.len();
    views.push(View {
        offset,
        length: bytes.len(),
        target,
    });
    index
}

fn component_bounds(
    bytes: &[u8],
    ncomp: usize,
    count: usize,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let vals = f32s(bytes)?;
    let expect = ncomp.checked_mul(count).ok_or("bounds")?;
    if vals.len() != expect {
        return Err("bounds");
    }
    let mut min = Vec::with_capacity(ncomp);
    let mut max = Vec::with_capacity(ncomp);
    for c in 0..ncomp {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..count {
            let v = vals[i * ncomp + c];
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        if count == 0 {
            lo = 0.0;
            hi = 0.0;
        }
        min.push(lo);
        max.push(hi);
    }
    Ok((min, max))
}

fn assemble_json(
    prims: &[String],
    views: &[View],
    accessors: &[Accessor],
    bin_len: usize,
) -> String {
    let mut json = String::from("{\"asset\":{\"version\":\"2.0\",\"generator\":\"SubMeshPack\"}");
    json.push_str(",\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}]");
    json.push_str(",\"meshes\":[{\"primitives\":[");
    for (i, prim) in prims.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(prim);
    }
    json.push_str("]}],\"accessors\":[");
    for (i, acc) in accessors.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&accessor_json(acc));
    }
    json.push_str("],\"bufferViews\":[");
    for (i, view) in views.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":{}}}",
            view.offset, view.length, view.target
        ));
    }
    json.push_str(&format!("],\"buffers\":[{{\"byteLength\":{bin_len}}}]}}"));
    json
}

fn accessor_json(acc: &Accessor) -> String {
    let mut s = format!(
        "{{\"bufferView\":{},\"componentType\":{},\"count\":{},\"type\":\"{}\"",
        acc.view, acc.component_type, acc.count, acc.ty
    );
    if let (Some(min), Some(max)) = (&acc.min, &acc.max) {
        s.push_str(",\"min\":");
        s.push_str(&f32_array(min));
        s.push_str(",\"max\":");
        s.push_str(&f32_array(max));
    }
    s.push('}');
    s
}

fn f32_array(vals: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format_f32(*v));
    }
    s.push(']');
    s
}

fn format_f32(v: f32) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    let mut s = format!("{v}");
    if s == "-0" {
        s = "0".into();
    }
    s
}

fn escape_json(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn wrap_glb(json: &[u8], bin: &[u8]) -> Vec<u8> {
    let json_pad = pad_len(json.len());
    let bin_pad = pad_len(bin.len());
    let json_chunk = json.len() + json_pad;
    let bin_chunk = bin.len() + bin_pad;
    let total = 12 + 8 + json_chunk + 8 + bin_chunk;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_chunk as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(json);
    out.extend(core::iter::repeat_n(b' ', json_pad));
    out.extend_from_slice(&(bin_chunk as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    out.extend(core::iter::repeat_n(0u8, bin_pad));
    out
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() & 3 != 0 {
        buf.push(0);
    }
}

fn pad_len(n: usize) -> usize {
    (4 - (n % 4)) % 4
}
