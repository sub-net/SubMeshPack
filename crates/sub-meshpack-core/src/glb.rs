//! GLB mesh-buffer and full scene-skeleton extractor (`#![no_std]` + `alloc`).

use crate::json::{parse_json, write_json, Json};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct AttrStream {
    pub name: String,
    /// glTF accessor componentType (`5120`=i8, `5121`=u8, `5122`=i16, `5123`=u16, `5125`=u32, `5126`=f32).
    pub comp_type: u32,
    pub ncomp: u8,
    pub normalized: bool,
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneStats {
    pub node_count: u32,
    pub material_count: u32,
    pub image_count: u32,
    pub skin_count: u32,
    pub animation_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimBinding {
    /// glTF `accessors` index for primitive indices, or `u32::MAX` if non-indexed.
    pub idx_acc: u32,
    /// glTF `accessors` indices matching `PrimMesh.attrs` in exact order.
    pub attr_accs: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct SceneSkeleton {
    /// Compact glTF JSON with kept `bufferViews` already patched to offsets in `[other_bin | pad4 | image_bin]`.
    pub template_json: Vec<u8>,
    /// Accessor binding table matching `prims` in exact order.
    pub bindings: Vec<PrimBinding>,
    /// Concatenated 4-byte-aligned non-image kept `bufferViews` (IBMs, animations, morph targets, etc.).
    pub other_bin: Vec<u8>,
    /// Concatenated 4-byte-aligned image `bufferViews` (stored verbatim).
    pub image_bin: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GlbMesh {
    pub file_bytes: usize,
    pub json_bytes: usize,
    pub bin_bytes: usize,
    pub image_bytes: usize,
    pub mesh_bytes: usize,
    pub other_view_bytes: usize,
    pub scene_stats: SceneStats,
    pub prims: Vec<PrimMesh>,
    pub scene: Option<SceneSkeleton>,
}

pub fn comp_type_size(comp_type: u32) -> Result<usize, &'static str> {
    match comp_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err("ctype"),
    }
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
    if version != 2 || length != data.len() || (length & 3) != 0 {
        return Err("glb header");
    }
    let mut off = 12usize;
    let mut chunk_idx = 0usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while length.saturating_sub(off) >= 8 {
        let clen = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        if (clen & 3) != 0 {
            return Err("chunk align");
        }
        let ctype = &data[off + 4..off + 8];
        off += 8;
        let end = off.checked_add(clen).ok_or("chunk overrun")?;
        if end > length {
            return Err("chunk overrun");
        }
        let payload = &data[off..end];
        if chunk_idx == 0 && ctype != b"JSON" {
            return Err("json first");
        }
        if ctype == b"JSON" {
            if json_chunk.is_some() {
                return Err("dup chunk");
            }
            json_chunk = Some(payload);
        } else if ctype == b"BIN\0" {
            if bin_chunk.is_some() {
                return Err("dup chunk");
            }
            bin_chunk = Some(payload);
        }
        off = end;
        chunk_idx += 1;
    }
    if off != length {
        return Err("glb trailing");
    }
    let json_bytes = json_chunk.ok_or("no json")?;
    let bin = bin_chunk.ok_or("no bin")?;
    let mut root = parse_json(trim_json(json_bytes))?;

    let scene_stats = SceneStats {
        node_count: json_arr_len(&root, "nodes"),
        material_count: json_arr_len(&root, "materials"),
        image_count: json_arr_len(&root, "images"),
        skin_count: json_arr_len(&root, "skins"),
        animation_count: json_arr_len(&root, "animations"),
    };

    let buffer_views = root
        .get("bufferViews")
        .and_then(Json::as_arr)
        .ok_or("bufferViews")?;
    let accessors = root
        .get("accessors")
        .and_then(Json::as_arr)
        .ok_or("accessors")?;
    let meshes = root.get("meshes").and_then(Json::as_arr).ok_or("meshes")?;

    let num_bvs = buffer_views.len();
    let num_accs = accessors.len();
    let mut is_image_bv = vec![false; num_bvs];
    let mut is_mesh_bv = vec![false; num_bvs];
    let mut replaced_accs = vec![false; num_accs];

    let mut image_bytes = 0usize;
    if let Some(images) = root.get("images").and_then(Json::as_arr) {
        for im in images {
            if let Some(bv) = im.get("bufferView").and_then(Json::as_usize) {
                if bv >= num_bvs {
                    return Err("image view");
                }
                if !is_image_bv[bv] {
                    is_image_bv[bv] = true;
                    image_bytes = image_bytes.saturating_add(
                        buffer_views[bv]
                            .get("byteLength")
                            .and_then(Json::as_usize)
                            .unwrap_or(0),
                    );
                }
            }
        }
    }

    let mut prims = Vec::new();
    let mut bindings = Vec::new();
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
            let mut attr_accs = Vec::new();
            let mut vertex_count: Option<u32> = None;
            for (name, idx) in pairs {
                let acc_i = idx.as_usize().ok_or("attr index")?;
                let acc = read_accessor(accessors, buffer_views, bin, acc_i)?;
                match vertex_count {
                    None => vertex_count = Some(acc.count),
                    Some(vc) if vc != acc.count => return Err("attr count mismatch"),
                    _ => {}
                }
                replaced_accs[acc_i] = true;
                is_mesh_bv[acc.view] = true;
                attr_accs.push(u32::try_from(acc_i).map_err(|_| "acc index")?);
                attrs.push(AttrStream {
                    name: name.clone(),
                    comp_type: acc.comp_type,
                    ncomp: acc.ncomp,
                    normalized: acc.normalized,
                    count: acc.count,
                    bytes: acc.bytes,
                });
            }
            let vertex_count = vertex_count.ok_or("no attrs")?;

            let (indices, index_count, index_comp_type, idx_acc) = match prim.get("indices") {
                Some(idx_val) => {
                    let idx_i = idx_val.as_usize().ok_or("indices")?;
                    let acc = read_accessor(accessors, buffer_views, bin, idx_i)?;
                    if acc.ncomp != 1 {
                        return Err("index ncomp");
                    }
                    if !matches!(acc.comp_type, 5121 | 5123 | 5125) {
                        return Err("ict");
                    }
                    replaced_accs[idx_i] = true;
                    is_mesh_bv[acc.view] = true;
                    let idx_acc_u32 = u32::try_from(idx_i).map_err(|_| "acc index")?;
                    (acc.bytes, acc.count, acc.comp_type, idx_acc_u32)
                }
                None => (Vec::new(), 0, 0, u32::MAX),
            };

            let mode = prim.get("mode").and_then(Json::as_u32).unwrap_or(4);
            if mode > 6 {
                return Err("mode");
            }
            bindings.push(PrimBinding { idx_acc, attr_accs });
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

    // Collect non-image bufferViews referenced by non-replaced accessors or sparse sub-objects.
    let mut is_other_bv = vec![false; num_bvs];
    for (acc_i, acc) in accessors.iter().enumerate() {
        if !replaced_accs[acc_i] {
            if let Some(bv) = acc.get("bufferView").and_then(Json::as_usize) {
                if bv >= num_bvs {
                    return Err("view");
                }
                if !is_image_bv[bv] {
                    is_other_bv[bv] = true;
                }
            }
        }
        if let Some(sparse) = acc.get("sparse") {
            for sub in ["indices", "values"] {
                if let Some(bv) = sparse
                    .get(sub)
                    .and_then(|s| s.get("bufferView"))
                    .and_then(Json::as_usize)
                {
                    if bv >= num_bvs {
                        return Err("view");
                    }
                    if !is_image_bv[bv] {
                        is_other_bv[bv] = true;
                    }
                }
            }
        }
    }
    // Also collect any bufferView referenced inside extensions/extras outside `accessors`/`images`.
    collect_extra_buffer_views(&root, &is_image_bv, &mut is_other_bv, num_bvs)?;

    let mut mesh_bytes = 0usize;
    let mut other_view_bytes = 0usize;
    for (bv_i, bv) in buffer_views.iter().enumerate() {
        let len = bv
            .get("byteLength")
            .and_then(Json::as_usize)
            .unwrap_or(0);
        if is_mesh_bv[bv_i] {
            mesh_bytes = mesh_bytes.saturating_add(len);
        }
        if is_other_bv[bv_i] {
            other_view_bytes = other_view_bytes.saturating_add(len);
        }
    }

    // Pack kept bufferViews into [other_bin | pad4 | image_bin] and patch Template JSON offsets.
    let mut other_bin = Vec::new();
    let mut new_offsets: Vec<Option<usize>> = vec![None; num_bvs];
    for (bv_i, bv) in buffer_views.iter().enumerate() {
        if !is_other_bv[bv_i] {
            continue;
        }
        let slice = slice_buffer_view(bv, bin)?;
        pad4(&mut other_bin);
        new_offsets[bv_i] = Some(other_bin.len());
        other_bin.extend_from_slice(slice);
    }

    let image_base = (other_bin.len() + 3) & !3;
    let mut image_bin = Vec::new();
    for (bv_i, bv) in buffer_views.iter().enumerate() {
        if !is_image_bv[bv_i] {
            continue;
        }
        let slice = slice_buffer_view(bv, bin)?;
        pad4(&mut image_bin);
        let final_off = image_base
            .checked_add(image_bin.len())
            .ok_or("scene overflow")?;
        new_offsets[bv_i] = Some(final_off);
        image_bin.extend_from_slice(slice);
    }

    // Compact Template JSON bufferViews (eliminating removed mesh views so rebuilt GLBs
    // never contain glTF-invalid byteLength=0 placeholders) and remap all retained refs.
    let mut bv_remap: Vec<Option<usize>> = vec![None; num_bvs];
    let mut kept_bvs = Vec::new();
    for (bv_i, bv) in buffer_views.iter().enumerate() {
        if let Some(off) = new_offsets[bv_i] {
            let new_idx = kept_bvs.len();
            bv_remap[bv_i] = Some(new_idx);
            let mut patched = bv.clone();
            patched.set_key("buffer", Json::Num(0.0));
            patched.set_key("byteOffset", Json::Num(off as f64));
            kept_bvs.push(patched);
        }
    }
    root.set_key("bufferViews", Json::Arr(kept_bvs));

    if let Some(images) = root.get_mut("images").and_then(Json::as_arr_mut) {
        for im in images {
            if let Some(bv) = im.get("bufferView").and_then(Json::as_usize) {
                let mapped = bv_remap.get(bv).copied().flatten().ok_or("image view")?;
                im.set_key("bufferView", Json::Num(mapped as f64));
            }
        }
    }
    if let Some(accs) = root.get_mut("accessors").and_then(Json::as_arr_mut) {
        for (acc_i, acc) in accs.iter_mut().enumerate() {
            if replaced_accs[acc_i] {
                acc.remove_key("bufferView");
            } else if let Some(bv) = acc.get("bufferView").and_then(Json::as_usize) {
                let mapped = bv_remap.get(bv).copied().flatten().ok_or("view")?;
                acc.set_key("bufferView", Json::Num(mapped as f64));
            }
            if let Some(sparse) = acc.get_mut("sparse") {
                for sub in ["indices", "values"] {
                    if let Some(sub_obj) = sparse.get_mut(sub) {
                        if let Some(bv) = sub_obj.get("bufferView").and_then(Json::as_usize) {
                            let mapped = bv_remap.get(bv).copied().flatten().ok_or("view")?;
                            sub_obj.set_key("bufferView", Json::Num(mapped as f64));
                        }
                    }
                }
            }
        }
    }
    remap_extra_buffer_views(&mut root, &bv_remap)?;

    let mut template_str = String::new();
    write_json(&root, &mut template_str);
    let scene = SceneSkeleton {
        template_json: template_str.into_bytes(),
        bindings,
        other_bin,
        image_bin,
    };

    Ok(GlbMesh {
        file_bytes: data.len(),
        json_bytes: json_bytes.len(),
        bin_bytes: bin.len(),
        image_bytes,
        mesh_bytes,
        other_view_bytes,
        scene_stats,
        prims,
        scene: Some(scene),
    })
}

fn json_arr_len(root: &Json, key: &str) -> u32 {
    root.get(key)
        .and_then(Json::as_arr)
        .map(|a| u32::try_from(a.len()).unwrap_or(u32::MAX))
        .unwrap_or(0)
}

fn slice_buffer_view<'a>(bv: &Json, bin: &'a [u8]) -> Result<&'a [u8], &'static str> {
    let buf_idx = bv.get("buffer").and_then(Json::as_usize).unwrap_or(0);
    if buf_idx != 0 {
        return Err("multi buffer");
    }
    let off = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let len = bv
        .get("byteLength")
        .and_then(Json::as_usize)
        .ok_or("view len")?;
    let end = off.checked_add(len).ok_or("view range")?;
    if end > bin.len() {
        return Err("view range");
    }
    Ok(&bin[off..end])
}

fn collect_extra_buffer_views(
    root: &Json,
    is_image_bv: &[bool],
    is_other_bv: &mut [bool],
    num_bvs: usize,
) -> Result<(), &'static str> {
    let Some(pairs) = root.as_obj() else {
        return Ok(());
    };
    for (k, v) in pairs {
        if k == "accessors" || k == "images" || k == "bufferViews" {
            continue;
        }
        walk_json_for_bvs(v, is_image_bv, is_other_bv, num_bvs)?;
    }
    Ok(())
}

fn walk_json_for_bvs(
    v: &Json,
    is_image_bv: &[bool],
    is_other_bv: &mut [bool],
    num_bvs: usize,
) -> Result<(), &'static str> {
    match v {
        Json::Arr(items) => {
            for item in items {
                walk_json_for_bvs(item, is_image_bv, is_other_bv, num_bvs)?;
            }
        }
        Json::Obj(pairs) => {
            for (k, val) in pairs {
                if k == "bufferView" {
                    if let Some(bv) = val.as_usize() {
                        if bv < num_bvs && !is_image_bv[bv] {
                            is_other_bv[bv] = true;
                        }
                    }
                } else {
                    walk_json_for_bvs(val, is_image_bv, is_other_bv, num_bvs)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn remap_extra_buffer_views(
    root: &mut Json,
    bv_remap: &[Option<usize>],
) -> Result<(), &'static str> {
    let Json::Obj(pairs) = root else {
        return Ok(());
    };
    for (k, v) in pairs.iter_mut() {
        if k == "accessors" || k == "images" || k == "bufferViews" {
            continue;
        }
        walk_json_remap_bvs(v, bv_remap)?;
    }
    Ok(())
}

fn walk_json_remap_bvs(v: &mut Json, bv_remap: &[Option<usize>]) -> Result<(), &'static str> {
    match v {
        Json::Arr(items) => {
            for item in items {
                walk_json_remap_bvs(item, bv_remap)?;
            }
        }
        Json::Obj(pairs) => {
            for (k, val) in pairs.iter_mut() {
                if k == "bufferView" {
                    if let Some(bv) = val.as_usize() {
                        if bv < bv_remap.len() {
                            let mapped = bv_remap[bv].ok_or("view")?;
                            *val = Json::Num(mapped as f64);
                        }
                    }
                } else {
                    walk_json_remap_bvs(val, bv_remap)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() & 3 != 0 {
        buf.push(0);
    }
}

fn trim_json(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && matches!(bytes[end - 1], b' ' | b'\n' | b'\r' | b'\t' | 0) {
        end -= 1;
    }
    &bytes[..end]
}

struct AccessorData {
    bytes: Vec<u8>,
    count: u32,
    ncomp: u8,
    comp_type: u32,
    normalized: bool,
    view: usize,
}

fn read_accessor(
    accessors: &[Json],
    views: &[Json],
    bin: &[u8],
    acc_i: usize,
) -> Result<AccessorData, &'static str> {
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
    let normalized = acc
        .get("normalized")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let ty = acc.get("type").and_then(Json::as_str).ok_or("type")?;
    let ncomp = match ty {
        "SCALAR" => 1u8,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => return Err("type"),
    };
    let csize = comp_type_size(ctype)?;
    let packed = csize.checked_mul(ncomp as usize).ok_or("acc range")?;
    let stride = view
        .get("byteStride")
        .and_then(Json::as_usize)
        .unwrap_or(packed);
    if stride < packed {
        return Err("stride");
    }
    let view_slice = slice_buffer_view(view, bin)?;
    let acc_off = acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let count_u = count as usize;
    let total_bytes = count_u.checked_mul(packed).ok_or("acc range")?;
    if count_u > 0 {
        let last_end = (count_u - 1)
            .checked_mul(stride)
            .and_then(|v| acc_off.checked_add(v))
            .and_then(|v| v.checked_add(packed))
            .ok_or("acc range")?;
        if last_end > view_slice.len() {
            return Err("acc range");
        }
    } else if acc_off > view_slice.len() {
        return Err("acc range");
    }
    let out = if stride == packed {
        view_slice[acc_off..acc_off + total_bytes].to_vec()
    } else {
        let mut out = Vec::with_capacity(total_bytes);
        for i in 0..count_u {
            let a = acc_off + i * stride;
            out.extend_from_slice(&view_slice[a..a + packed]);
        }
        out
    };
    Ok(AccessorData {
        bytes: out,
        count,
        ncomp,
        comp_type: ctype,
        normalized,
        view: view_i,
    })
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
