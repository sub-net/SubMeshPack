//! Read-only GLB mesh-buffer extractor.

use crate::json::{parse_json, Json};
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct AttrStream {
    pub name: String,
    pub ncomp: u8,
    pub count: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct PrimMesh {
    pub vertex_count: u32,
    pub index_count: u32,
    /// glTF index accessor componentType (`5121` u8, `5123` u16, `5125` u32), or `0` for non-indexed primitives.
    pub index_comp_type: u32,
    /// glTF primitive mode. `4` is TRIANGLES.
    pub mode: u32,
    pub attrs: Vec<AttrStream>,
    pub indices: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GlbMesh {
    pub file_bytes: usize,
    pub json_bytes: usize,
    pub bin_bytes: usize,
    pub image_bytes: usize,
    pub mesh_bytes: usize,
    pub other_view_bytes: usize,
    pub prims: Vec<PrimMesh>,
}

pub fn parse_glb(data: &[u8]) -> Result<GlbMesh, &'static str> {
    if data.len() < 12 {
        return Err("glb short");
    }
    if &data[0..4] != b"glTF" {
        return Err("glb magic");
    }
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let length = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if version != 2 || length != data.len() {
        return Err("glb header");
    }
    let mut off = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while length.saturating_sub(off) >= 8 {
        let clen = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let ctype = &data[off + 4..off + 8];
        off += 8;
        let end = off.checked_add(clen).ok_or("chunk overrun")?;
        if end > length {
            return Err("chunk overrun");
        }
        let payload = &data[off..end];
        if ctype == b"JSON" {
            json_chunk = Some(payload);
        } else if ctype == b"BIN\0" {
            bin_chunk = Some(payload);
        }
        off = end;
    }
    let json_bytes = json_chunk.ok_or("no json")?;
    let bin = bin_chunk.ok_or("no bin")?;
    let json = parse_json(trim_json(json_bytes))?;

    let buffer_views = json
        .get("bufferViews")
        .and_then(Json::as_arr)
        .ok_or("bufferViews")?;
    let accessors = json
        .get("accessors")
        .and_then(Json::as_arr)
        .ok_or("accessors")?;
    let meshes = json.get("meshes").and_then(Json::as_arr).ok_or("meshes")?;

    let mut image_views = Vec::new();
    let mut image_bytes = 0usize;
    if let Some(images) = json.get("images").and_then(Json::as_arr) {
        for im in images {
            if let Some(bv) = im.get("bufferView").and_then(Json::as_usize) {
                image_views.push(bv);
                image_bytes = image_bytes.saturating_add(
                    buffer_views
                        .get(bv)
                        .and_then(|v| v.get("byteLength"))
                        .and_then(Json::as_usize)
                        .unwrap_or(0),
                );
            }
        }
    }

    let mut mesh_views = Vec::new();
    let mut prims = Vec::new();
    for mesh in meshes {
        let primitives = mesh
            .get("primitives")
            .and_then(Json::as_arr)
            .ok_or("primitives")?;
        for prim in primitives {
            let attrs_obj = prim.get("attributes").ok_or("attributes")?;
            let pairs = match attrs_obj {
                Json::Obj(p) => p,
                _ => return Err("attributes obj"),
            };
            let mut attrs = Vec::new();
            let mut vertex_count: Option<u32> = None;
            for (name, idx) in pairs {
                let acc_i = idx.as_usize().ok_or("attr index")?;
                let (bytes, count, ncomp, ctype, view) =
                    read_accessor(accessors, buffer_views, bin, acc_i)?;
                if ctype != 5126 {
                    return Err("attr ctype");
                }
                match vertex_count {
                    None => vertex_count = Some(count),
                    Some(vc) if vc != count => return Err("attr count mismatch"),
                    _ => {}
                }
                if !mesh_views.contains(&view) {
                    mesh_views.push(view);
                }
                attrs.push(AttrStream {
                    name: name.clone(),
                    ncomp,
                    count,
                    bytes,
                });
            }
            let vertex_count = vertex_count.ok_or("no attrs")?;

            let (indices, index_count, index_comp_type) = match prim.get("indices") {
                Some(idx_val) => {
                    let idx_i = idx_val.as_usize().ok_or("indices")?;
                    let (indices, index_count, ncomp, ctype, view) =
                        read_accessor(accessors, buffer_views, bin, idx_i)?;
                    if ncomp != 1 {
                        return Err("index ncomp");
                    }
                    if !matches!(ctype, 5121 | 5123 | 5125) {
                        return Err("ict");
                    }
                    if !mesh_views.contains(&view) {
                        mesh_views.push(view);
                    }
                    (indices, index_count, ctype)
                }
                None => (Vec::new(), 0, 0),
            };

            let mode = prim.get("mode").and_then(Json::as_u32).unwrap_or(4);
            if mode > 6 {
                return Err("mode");
            }
            prims.push(PrimMesh {
                vertex_count,
                index_count,
                index_comp_type,
                mode,
                attrs,
                indices,
            });
        }
    }

    let mut mesh_bytes = 0usize;
    for &v in &mesh_views {
        mesh_bytes = mesh_bytes.saturating_add(
            buffer_views
                .get(v)
                .and_then(|bv| bv.get("byteLength"))
                .and_then(Json::as_usize)
                .unwrap_or(0),
        );
    }
    let mut other_view_bytes = 0usize;
    for (i, bv) in buffer_views.iter().enumerate() {
        if mesh_views.contains(&i) || image_views.contains(&i) {
            continue;
        }
        other_view_bytes = other_view_bytes
            .saturating_add(bv.get("byteLength").and_then(Json::as_usize).unwrap_or(0));
    }

    Ok(GlbMesh {
        file_bytes: data.len(),
        json_bytes: json_bytes.len(),
        bin_bytes: bin.len(),
        image_bytes,
        mesh_bytes,
        other_view_bytes,
        prims,
    })
}

fn trim_json(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && matches!(bytes[end - 1], b' ' | b'\n' | b'\r' | b'\t' | 0) {
        end -= 1;
    }
    &bytes[..end]
}

fn read_accessor(
    accessors: &[Json],
    views: &[Json],
    bin: &[u8],
    acc_i: usize,
) -> Result<(Vec<u8>, u32, u8, u32, usize), &'static str> {
    let acc = accessors.get(acc_i).ok_or("accessor")?;
    if acc.get("sparse").is_some() {
        return Err("sparse");
    }
    let view_i = acc
        .get("bufferView")
        .and_then(Json::as_usize)
        .ok_or("acc view")?;
    let view = views.get(view_i).ok_or("view")?;
    let count = acc.get("count").and_then(Json::as_u32).ok_or("count")?;
    let ctype = acc
        .get("componentType")
        .and_then(Json::as_u32)
        .ok_or("ctype")?;
    let ty = acc.get("type").and_then(Json::as_str).ok_or("type")?;
    let ncomp = match ty {
        "SCALAR" => 1u8,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => return Err("type"),
    };
    let csize = match ctype {
        5121 => 1usize,
        5123 => 2,
        5125 | 5126 => 4,
        _ => return Err("ctype"),
    };
    let packed = csize.checked_mul(ncomp as usize).ok_or("acc range")?;
    let stride = view
        .get("byteStride")
        .and_then(Json::as_usize)
        .unwrap_or(packed);
    if stride < packed {
        return Err("stride");
    }
    let view_off = view.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let acc_off = acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let start = view_off.checked_add(acc_off).ok_or("acc range")?;
    let count_u = count as usize;
    let total_bytes = count_u.checked_mul(packed).ok_or("acc range")?;
    if count_u > 0 {
        let last_end = (count_u - 1)
            .checked_mul(stride)
            .and_then(|v| start.checked_add(v))
            .and_then(|v| v.checked_add(packed))
            .ok_or("acc range")?;
        if last_end > bin.len() {
            return Err("acc range");
        }
    } else if start > bin.len() {
        return Err("acc range");
    }
    let mut out = Vec::with_capacity(total_bytes);
    for i in 0..count_u {
        let a = start + i * stride;
        out.extend_from_slice(&bin[a..a + packed]);
    }
    Ok((out, count, ncomp, ctype, view_i))
}

pub fn f32s(bytes: &[u8]) -> Result<Vec<f32>, &'static str> {
    if bytes.len() & 3 != 0 {
        return Err("f32 align");
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes(c.try_into().unwrap()));
    }
    Ok(out)
}

pub fn u32s_from_indices(bytes: &[u8], comp_type: u32) -> Result<Vec<u32>, &'static str> {
    match comp_type {
        5125 => {
            if bytes.len() & 3 != 0 {
                return Err("u32 idx");
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
        5123 => {
            if bytes.len() & 1 != 0 {
                return Err("u16 idx");
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect())
        }
        5121 => Ok(bytes.iter().map(|&b| b as u32).collect()),
        0 if bytes.is_empty() => Ok(Vec::new()),
        _ => Err("idx type"),
    }
}
