//! Rebuild a glTF 2.0 GLB from decoded mesh primitives and optional full scene skeleton.

use crate::codec::DecodedMesh;
use crate::glb::{comp_type_size, AttrStream, PrimMesh, SceneSkeleton};
use crate::json::{parse_json, write_json, Json};
use alloc::format;
use alloc::string::String;
use alloc::vec;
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
    normalized: bool,
    ncomp: u8,
    bounds: Option<([f32; 4], [f32; 4])>,
}

/// Serialize reconstructed primitives (and full scene skeleton when present) into a GLB container.
pub fn write_glb(mesh: &DecodedMesh) -> Result<Vec<u8>, &'static str> {
    if let Some(scene) = &mesh.scene {
        return write_glb_with_scene(&mesh.prims, scene);
    }
    write_glb_minimal(&mesh.prims)
}

fn write_glb_with_scene(
    prims: &[PrimMesh],
    scene: &SceneSkeleton,
) -> Result<Vec<u8>, &'static str> {
    if scene.bindings.len() != prims.len() {
        return Err("scene bindings");
    }
    let mut root = parse_json(&scene.template_json)?;

    // Build flat primitive -> (mesh_i, prim_i) map to support shared accessor cloning.
    let prim_locs = collect_prim_locs(&root)?;
    if prim_locs.len() != prims.len() {
        return Err("scene prims");
    }

    let acc_count = root
        .get("accessors")
        .and_then(Json::as_arr)
        .ok_or("scene accessors")?
        .len();
    let extra_bvs: usize = prims
        .iter()
        .map(|p| p.attrs.len() + usize::from(p.index_count > 0))
        .sum();
    root.get_mut("bufferViews")
        .and_then(Json::as_arr_mut)
        .ok_or("scene views")?
        .reserve(extra_bvs);

    // Track exact BIN chunk offsets without building an intermediate `bin` Vec;
    // bytes are streamed straight into the single pre-sized GLB output buffer below.
    let mut bin_cursor = align4(scene.other_bin.len())?;
    bin_cursor = align4(
        bin_cursor
            .checked_add(scene.image_bin.len())
            .ok_or("bin overflow")?,
    )?;

    let mut used_accs = vec![false; acc_count];

    for ((prim, bind), (mesh_i, prim_i)) in prims
        .iter()
        .zip(scene.bindings.iter())
        .zip(prim_locs.iter().copied())
    {
        if prim.mode > 6 {
            return Err("mode");
        }
        if prim.attrs.is_empty() || bind.attr_accs.len() != prim.attrs.len() {
            return Err("scene bindings");
        }

        for (attr, &acc_idx_u32) in prim.attrs.iter().zip(bind.attr_accs.iter()) {
            let ty = ncomp_type_str(attr.ncomp)?;
            let csize = comp_type_size(attr.comp_type)?;
            let expect = (attr.count as usize)
                .checked_mul(attr.ncomp as usize)
                .and_then(|v| v.checked_mul(csize))
                .ok_or("attr bytes")?;
            if attr.bytes.len() != expect {
                return Err("attr bytes");
            }
            // glTF 2.0 requires `min`/`max` on `POSITION` accessors only; remove any stale
            // bounds on other float attributes without scanning them.
            let bounds = if attr.comp_type == 5126 && attr.count > 0 && attr.name == "POSITION" {
                Some(component_bounds(
                    &attr.bytes,
                    attr.ncomp as usize,
                    attr.count as usize,
                )?)
            } else {
                None
            };

            let new_bv =
                append_scene_bv(&mut root, &mut bin_cursor, attr.bytes.len(), ARRAY_BUFFER)?;
            let target_acc = claim_or_clone_accessor(
                &mut root,
                &mut used_accs,
                acc_idx_u32 as usize,
                mesh_i,
                prim_i,
                Some(&attr.name),
            )?;
            let acc_obj = root
                .get_mut("accessors")
                .and_then(Json::as_arr_mut)
                .and_then(|a| a.get_mut(target_acc))
                .ok_or("scene accessors")?;
            acc_obj.set_key("bufferView", Json::Num(new_bv as f64));
            acc_obj.set_key("byteOffset", Json::Num(0.0));
            acc_obj.set_key("componentType", Json::Num(attr.comp_type as f64));
            acc_obj.set_key("count", Json::Num(attr.count as f64));
            acc_obj.set_key("type", Json::Str(String::from(ty)));
            if attr.normalized {
                acc_obj.set_key("normalized", Json::Bool(true));
            } else {
                acc_obj.remove_key("normalized");
            }
            acc_obj.remove_key("sparse");
            if let Some((min, max)) = bounds {
                let nc = attr.ncomp as usize;
                acc_obj.set_key("min", f32s_to_json_arr(&min[..nc]));
                acc_obj.set_key("max", f32s_to_json_arr(&max[..nc]));
            } else if attr.comp_type == 5126 {
                acc_obj.remove_key("min");
                acc_obj.remove_key("max");
            }
        }

        if prim.index_count > 0 {
            if bind.idx_acc == u32::MAX {
                return Err("scene idx acc");
            }
            let width = index_width(prim.index_comp_type)?;
            let expect = (prim.index_count as usize)
                .checked_mul(width)
                .ok_or("idx bytes")?;
            if prim.indices.len() != expect {
                return Err("idx bytes");
            }
            let new_bv = append_scene_bv(
                &mut root,
                &mut bin_cursor,
                prim.indices.len(),
                ELEMENT_ARRAY_BUFFER,
            )?;
            let target_acc = claim_or_clone_accessor(
                &mut root,
                &mut used_accs,
                bind.idx_acc as usize,
                mesh_i,
                prim_i,
                None,
            )?;
            let acc_obj = root
                .get_mut("accessors")
                .and_then(Json::as_arr_mut)
                .and_then(|a| a.get_mut(target_acc))
                .ok_or("scene accessors")?;
            acc_obj.set_key("bufferView", Json::Num(new_bv as f64));
            acc_obj.set_key("byteOffset", Json::Num(0.0));
            acc_obj.set_key("componentType", Json::Num(prim.index_comp_type as f64));
            acc_obj.set_key("count", Json::Num(prim.index_count as f64));
            acc_obj.set_key("type", Json::Str(String::from("SCALAR")));
            acc_obj.remove_key("sparse");
        } else if !prim.indices.is_empty() {
            return Err("idx bytes");
        }
    }

    let bin_len = bin_cursor;
    let buffers = root
        .get_mut("buffers")
        .and_then(Json::as_arr_mut)
        .ok_or("scene buffers")?;
    if let Some(buf0) = buffers.first_mut() {
        buf0.set_key("byteLength", Json::Num(bin_len as f64));
    } else {
        buffers.push(Json::Obj(vec![(
            String::from("byteLength"),
            Json::Num(bin_len as f64),
        )]));
    }

    let mut json_str = String::with_capacity(
        scene
            .template_json
            .len()
            .saturating_add(extra_bvs.saturating_mul(72)),
    );
    write_json(&root, &mut json_str);

    write_glb_with_payloads(
        json_str.as_bytes(),
        bin_len,
        &[&scene.other_bin, &scene.image_bin],
        prims,
    )
}

fn collect_prim_locs(root: &Json) -> Result<Vec<(usize, usize)>, &'static str> {
    let meshes = root
        .get("meshes")
        .and_then(Json::as_arr)
        .ok_or("scene meshes")?;
    let mut locs = Vec::new();
    for (mesh_i, mesh) in meshes.iter().enumerate() {
        let primitives = mesh
            .get("primitives")
            .and_then(Json::as_arr)
            .ok_or("scene primitives")?;
        for prim_i in 0..primitives.len() {
            locs.push((mesh_i, prim_i));
        }
    }
    Ok(locs)
}

fn append_scene_bv(
    root: &mut Json,
    bin_cursor: &mut usize,
    byte_len: usize,
    target: u32,
) -> Result<usize, &'static str> {
    *bin_cursor = align4(*bin_cursor)?;
    let offset = *bin_cursor;
    *bin_cursor = bin_cursor.checked_add(byte_len).ok_or("bin overflow")?;
    let bvs = root
        .get_mut("bufferViews")
        .and_then(Json::as_arr_mut)
        .ok_or("scene views")?;
    let idx = bvs.len();
    bvs.push(Json::Obj(vec![
        (String::from("buffer"), Json::Num(0.0)),
        (String::from("byteOffset"), Json::Num(offset as f64)),
        (String::from("byteLength"), Json::Num(byte_len as f64)),
        (String::from("target"), Json::Num(target as f64)),
    ]));
    Ok(idx)
}

fn claim_or_clone_accessor(
    root: &mut Json,
    used_accs: &mut Vec<bool>,
    acc_i: usize,
    mesh_i: usize,
    prim_i: usize,
    attr_name: Option<&str>,
) -> Result<usize, &'static str> {
    let accs = root
        .get_mut("accessors")
        .and_then(Json::as_arr_mut)
        .ok_or("scene accessors")?;
    if acc_i >= used_accs.len() || acc_i >= accs.len() {
        return Err("scene acc range");
    }
    if !used_accs[acc_i] {
        used_accs[acc_i] = true;
        return Ok(acc_i);
    }
    // Shared accessor across multiple primitives: clone to a new accessor index and update ref.
    let cloned = accs[acc_i].clone();
    let new_idx = accs.len();
    accs.push(cloned);
    used_accs.push(true);

    let prim_obj = root
        .get_mut("meshes")
        .and_then(Json::as_arr_mut)
        .and_then(|m| m.get_mut(mesh_i))
        .and_then(|m| m.get_mut("primitives"))
        .and_then(Json::as_arr_mut)
        .and_then(|p| p.get_mut(prim_i))
        .ok_or("scene prims")?;
    if let Some(name) = attr_name {
        let attrs = prim_obj.get_mut("attributes").ok_or("scene attrs")?;
        attrs.set_key(name, Json::Num(new_idx as f64));
    } else {
        prim_obj.set_key("indices", Json::Num(new_idx as f64));
    }
    Ok(new_idx)
}

fn f32s_to_json_arr(vals: &[f32]) -> Json {
    Json::Arr(
        vals.iter()
            .map(|&v| Json::Num(if v.is_finite() { v as f64 } else { 0.0 }))
            .collect(),
    )
}

fn write_glb_minimal(prims: &[PrimMesh]) -> Result<Vec<u8>, &'static str> {
    let mut bin_cursor = 0usize;
    let total_views: usize = prims
        .iter()
        .map(|p| p.attrs.len() + usize::from(p.index_count > 0))
        .sum();
    let mut views = Vec::with_capacity(total_views);
    let mut accessors = Vec::with_capacity(total_views);
    let mut prims_json = Vec::with_capacity(prims.len());

    for prim in prims {
        prims_json.push(write_primitive_minimal(
            prim,
            &mut bin_cursor,
            &mut views,
            &mut accessors,
        )?);
    }

    let bin_len = bin_cursor;
    let json = assemble_json(&prims_json, &views, &accessors, bin_len);
    write_glb_with_payloads(json.as_bytes(), bin_len, &[], prims)
}

fn write_primitive_minimal(
    prim: &PrimMesh,
    bin_cursor: &mut usize,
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
        let acc = push_attr(attr, bin_cursor, views, accessors)?;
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

    let idx_acc = push_indices(prim, bin_cursor, views, accessors)?;
    Ok(format!(
        "{{\"attributes\":{attr_json},\"indices\":{idx_acc},\"mode\":{}}}",
        prim.mode
    ))
}

fn ncomp_type_str(ncomp: u8) -> Result<&'static str, &'static str> {
    match ncomp {
        1 => Ok("SCALAR"),
        2 => Ok("VEC2"),
        3 => Ok("VEC3"),
        4 => Ok("VEC4"),
        _ => Err("ncomp"),
    }
}

fn index_width(comp_type: u32) -> Result<usize, &'static str> {
    match comp_type {
        5121 => Ok(1),
        5123 => Ok(2),
        5125 => Ok(4),
        _ => Err("ict"),
    }
}

fn push_attr(
    attr: &AttrStream,
    bin_cursor: &mut usize,
    views: &mut Vec<View>,
    accessors: &mut Vec<Accessor>,
) -> Result<usize, &'static str> {
    let ty = ncomp_type_str(attr.ncomp)?;
    let csize = comp_type_size(attr.comp_type)?;
    let expect = (attr.count as usize)
        .checked_mul(attr.ncomp as usize)
        .and_then(|v| v.checked_mul(csize))
        .ok_or("attr bytes")?;
    if attr.bytes.len() != expect {
        return Err("attr bytes");
    }
    let bounds = if attr.comp_type == 5126 && attr.count > 0 && attr.name == "POSITION" {
        Some(component_bounds(
            &attr.bytes,
            attr.ncomp as usize,
            attr.count as usize,
        )?)
    } else {
        None
    };
    let view = append_view(bin_cursor, attr.bytes.len(), ARRAY_BUFFER, views)?;
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: attr.comp_type,
        count: attr.count,
        ty,
        normalized: attr.normalized,
        ncomp: attr.ncomp,
        bounds,
    });
    Ok(acc)
}

fn push_indices(
    prim: &PrimMesh,
    bin_cursor: &mut usize,
    views: &mut Vec<View>,
    accessors: &mut Vec<Accessor>,
) -> Result<usize, &'static str> {
    let width = index_width(prim.index_comp_type)?;
    let expect = (prim.index_count as usize)
        .checked_mul(width)
        .ok_or("idx bytes")?;
    if prim.indices.len() != expect {
        return Err("idx bytes");
    }
    let view = append_view(bin_cursor, prim.indices.len(), ELEMENT_ARRAY_BUFFER, views)?;
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: prim.index_comp_type,
        count: prim.index_count,
        ty: "SCALAR",
        normalized: false,
        ncomp: 1,
        bounds: None,
    });
    Ok(acc)
}

fn append_view(
    bin_cursor: &mut usize,
    byte_len: usize,
    target: u32,
    views: &mut Vec<View>,
) -> Result<usize, &'static str> {
    *bin_cursor = align4(*bin_cursor)?;
    let offset = *bin_cursor;
    *bin_cursor = bin_cursor.checked_add(byte_len).ok_or("bin overflow")?;
    let index = views.len();
    views.push(View {
        offset,
        length: byte_len,
        target,
    });
    Ok(index)
}

/// Zero-allocation in-place component bounds over little-endian `f32` bytes.
fn component_bounds(
    bytes: &[u8],
    ncomp: usize,
    count: usize,
) -> Result<([f32; 4], [f32; 4]), &'static str> {
    if ncomp == 0 || ncomp > 4 {
        return Err("bounds");
    }
    let expect = ncomp
        .checked_mul(count)
        .and_then(|v| v.checked_mul(4))
        .ok_or("bounds")?;
    if bytes.len() != expect {
        return Err("bounds");
    }
    if count == 0 {
        return Ok(([0.0; 4], [0.0; 4]));
    }
    let mut min = [f32::INFINITY; 4];
    let mut max = [f32::NEG_INFINITY; 4];
    match ncomp {
        3 => {
            let (mut lo0, mut lo1, mut lo2) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let (mut hi0, mut hi1, mut hi2) =
                (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for chunk in bytes.chunks_exact(12) {
                let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                if x < lo0 {
                    lo0 = x;
                }
                if x > hi0 {
                    hi0 = x;
                }
                if y < lo1 {
                    lo1 = y;
                }
                if y > hi1 {
                    hi1 = y;
                }
                if z < lo2 {
                    lo2 = z;
                }
                if z > hi2 {
                    hi2 = z;
                }
            }
            min[0] = lo0;
            min[1] = lo1;
            min[2] = lo2;
            max[0] = hi0;
            max[1] = hi1;
            max[2] = hi2;
        }
        2 => {
            let (mut lo0, mut lo1) = (f32::INFINITY, f32::INFINITY);
            let (mut hi0, mut hi1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for chunk in bytes.chunks_exact(8) {
                let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                if x < lo0 {
                    lo0 = x;
                }
                if x > hi0 {
                    hi0 = x;
                }
                if y < lo1 {
                    lo1 = y;
                }
                if y > hi1 {
                    hi1 = y;
                }
            }
            min[0] = lo0;
            min[1] = lo1;
            max[0] = hi0;
            max[1] = hi1;
        }
        4 => {
            for chunk in bytes.chunks_exact(16) {
                for c in 0..4 {
                    let o = c * 4;
                    let v = f32::from_le_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]]);
                    if v < min[c] {
                        min[c] = v;
                    }
                    if v > max[c] {
                        max[c] = v;
                    }
                }
            }
        }
        _ => {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            min[0] = lo;
            max[0] = hi;
        }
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
    if acc.normalized {
        s.push_str(",\"normalized\":true");
    }
    if let Some((min, max)) = &acc.bounds {
        let nc = acc.ncomp as usize;
        s.push_str(",\"min\":");
        s.push_str(&f32_array(&min[..nc]));
        s.push_str(",\"max\":");
        s.push_str(&f32_array(&max[..nc]));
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

#[cfg(feature = "parallel")]
const PARALLEL_BIN_COPY_THRESHOLD: usize = 1024 * 1024;

fn write_glb_with_payloads(
    json: &[u8],
    bin_len: usize,
    prefix_bins: &[&[u8]],
    prims: &[PrimMesh],
) -> Result<Vec<u8>, &'static str> {
    #[cfg(feature = "parallel")]
    {
        let prefix_bytes: usize = prefix_bins.iter().map(|b| b.len()).sum();
        let prim_bytes: usize = prims
            .iter()
            .map(|p| {
                p.attrs.iter().map(|a| a.bytes.len()).sum::<usize>()
                    + if p.index_count > 0 {
                        p.indices.len()
                    } else {
                        0
                    }
            })
            .sum();
        if prefix_bytes.saturating_add(prim_bytes) >= PARALLEL_BIN_COPY_THRESHOLD {
            return write_glb_parallel(json, bin_len, prefix_bins, prims);
        }
    }
    write_glb_serial(json, bin_len, prefix_bins, prims)
}

fn write_glb_serial(
    json: &[u8],
    bin_len: usize,
    prefix_bins: &[&[u8]],
    prims: &[PrimMesh],
) -> Result<Vec<u8>, &'static str> {
    let (mut out, expected_total) = start_glb_buffer(json, bin_len)?;
    for pbin in prefix_bins {
        out.extend_from_slice(pbin);
        pad4(&mut out);
    }
    for prim in prims {
        for attr in &prim.attrs {
            pad4(&mut out);
            out.extend_from_slice(&attr.bytes);
        }
        if prim.index_count > 0 {
            pad4(&mut out);
            out.extend_from_slice(&prim.indices);
        }
    }
    pad4(&mut out);
    debug_assert_eq!(out.len(), expected_total);
    Ok(out)
}

#[cfg(feature = "parallel")]
fn write_glb_parallel(
    json: &[u8],
    bin_len: usize,
    prefix_bins: &[&[u8]],
    prims: &[PrimMesh],
) -> Result<Vec<u8>, &'static str> {
    use rayon::prelude::*;

    let json_pad = pad_len(json.len());
    let bin_pad = pad_len(bin_len);
    let json_chunk = json.len().checked_add(json_pad).ok_or("glb overflow")?;
    let bin_chunk = bin_len.checked_add(bin_pad).ok_or("glb overflow")?;
    let total = 12usize
        .checked_add(8)
        .and_then(|v| v.checked_add(json_chunk))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(bin_chunk))
        .ok_or("glb overflow")?;
    let total_u32 = u32::try_from(total).map_err(|_| "glb overflow")?;
    let json_chunk_u32 = u32::try_from(json_chunk).map_err(|_| "glb overflow")?;
    let bin_chunk_u32 = u32::try_from(bin_chunk).map_err(|_| "glb overflow")?;

    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(b"glTF");
    out[4..8].copy_from_slice(&2u32.to_le_bytes());
    out[8..12].copy_from_slice(&total_u32.to_le_bytes());
    out[12..16].copy_from_slice(&json_chunk_u32.to_le_bytes());
    out[16..20].copy_from_slice(b"JSON");
    out[20..20 + json.len()].copy_from_slice(json);
    out[20 + json.len()..20 + json_chunk].fill(b' ');
    let bin_hdr = 20 + json_chunk;
    out[bin_hdr..bin_hdr + 4].copy_from_slice(&bin_chunk_u32.to_le_bytes());
    out[bin_hdr + 4..bin_hdr + 8].copy_from_slice(b"BIN\0");
    let bin_start = bin_hdr + 8;

    let mut segs: Vec<(usize, &[u8])> = Vec::new();
    let mut off = 0usize;
    for &pbin in prefix_bins {
        off = align4(off)?;
        if !pbin.is_empty() {
            segs.push((off, pbin));
            off = off.checked_add(pbin.len()).ok_or("bin overflow")?;
        }
    }
    for prim in prims {
        for attr in &prim.attrs {
            off = align4(off)?;
            if !attr.bytes.is_empty() {
                segs.push((off, &attr.bytes));
                off = off.checked_add(attr.bytes.len()).ok_or("bin overflow")?;
            }
        }
        if prim.index_count > 0 {
            off = align4(off)?;
            if !prim.indices.is_empty() {
                segs.push((off, &prim.indices));
                off = off.checked_add(prim.indices.len()).ok_or("bin overflow")?;
            }
        }
    }
    debug_assert!(off <= bin_chunk);

    const COPY_CHUNK: usize = 256 * 1024;
    let mut cursor = 0usize;
    let mut rest: &mut [u8] = &mut out[bin_start..];
    let mut tasks: Vec<(&mut [u8], &[u8])> = Vec::with_capacity(segs.len());
    for (seg_off, src) in segs {
        let skip = seg_off - cursor;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (mut dst, tail) = after_skip.split_at_mut(src.len());
        rest = tail;
        cursor = seg_off + src.len();
        let mut s = src;
        while dst.len() > COPY_CHUNK {
            let (dh, dt) = dst.split_at_mut(COPY_CHUNK);
            let (sh, st) = s.split_at(COPY_CHUNK);
            tasks.push((dh, sh));
            dst = dt;
            s = st;
        }
        if !dst.is_empty() {
            tasks.push((dst, s));
        }
    }
    tasks
        .into_par_iter()
        .for_each(|(dst, src)| dst.copy_from_slice(src));
    Ok(out)
}

/// Allocate the exact-sized GLB output buffer and emit the 12-byte GLB header,
/// padded JSON chunk, and BIN chunk header so BIN payloads can be streamed directly.
fn start_glb_buffer(json: &[u8], bin_len: usize) -> Result<(Vec<u8>, usize), &'static str> {
    let json_pad = pad_len(json.len());
    let bin_pad = pad_len(bin_len);
    let json_chunk = json.len().checked_add(json_pad).ok_or("glb overflow")?;
    let bin_chunk = bin_len.checked_add(bin_pad).ok_or("glb overflow")?;
    let total = 12usize
        .checked_add(8)
        .and_then(|v| v.checked_add(json_chunk))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(bin_chunk))
        .ok_or("glb overflow")?;
    let total_u32 = u32::try_from(total).map_err(|_| "glb overflow")?;
    let json_chunk_u32 = u32::try_from(json_chunk).map_err(|_| "glb overflow")?;
    let bin_chunk_u32 = u32::try_from(bin_chunk).map_err(|_| "glb overflow")?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());
    out.extend_from_slice(&json_chunk_u32.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(json);
    out.extend(core::iter::repeat_n(b' ', json_pad));
    out.extend_from_slice(&bin_chunk_u32.to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    Ok((out, total))
}

#[inline]
fn align4(n: usize) -> Result<usize, &'static str> {
    let rem = n & 3;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(4 - rem).ok_or("bin overflow")
    }
}

#[inline]
fn pad4(buf: &mut Vec<u8>) {
    let rem = buf.len() & 3;
    if rem != 0 {
        const ZEROS: [u8; 3] = [0; 3];
        buf.extend_from_slice(&ZEROS[..4 - rem]);
    }
}

#[inline]
fn pad_len(n: usize) -> usize {
    (4 - (n & 3)) & 3
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    #[test]
    fn write_glb_parallel_matches_serial_bit_for_bit() {
        let count = 40_000u32; // > 1 MiB across POSITION + COLOR_0 + indices
        let pos: Vec<u8> = (0..(count as usize) * 12)
            .map(|i| ((i * 13 + 5) & 0xFF) as u8)
            .collect();
        let u8_attr: Vec<u8> = (0..1003usize) // intentionally unaligned length
            .map(|i| ((i * 7 + 3) & 0xFF) as u8)
            .collect();
        let color: Vec<u8> = (0..(count as usize) * 16)
            .map(|i| ((i * 19 + 1) & 0xFF) as u8)
            .collect();
        let indices: Vec<u8> = (0..(count as usize) * 4)
            .map(|i| ((i * 31 + 11) & 0xFF) as u8)
            .collect();
        let other_bin: Vec<u8> = vec![0xAA, 0xBB, 0xCC]; // unaligned prefix
        let image_bin: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D]; // unaligned prefix

        let prim = PrimMesh {
            vertex_count: count,
            index_count: count,
            index_comp_type: 5125,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count,
                    bytes: pos,
                },
                AttrStream {
                    name: String::from("JOINTS_0"),
                    comp_type: 5121,
                    ncomp: 1,
                    normalized: false,
                    count: u8_attr.len() as u32,
                    bytes: u8_attr,
                },
                AttrStream {
                    name: String::from("COLOR_0"),
                    comp_type: 5126,
                    ncomp: 4,
                    normalized: false,
                    count,
                    bytes: color,
                },
            ],
            indices,
        };
        let prims = vec![prim];
        let json = br#"{"asset":{"version":"2.0"}}"#; // length 27 (needs 1 space pad)

        // With unaligned scene prefixes
        let mut bin_len = align4(other_bin.len()).unwrap();
        bin_len = align4(bin_len + image_bin.len()).unwrap();
        for a in &prims[0].attrs {
            bin_len = align4(bin_len).unwrap() + a.bytes.len();
        }
        bin_len = align4(bin_len).unwrap() + prims[0].indices.len();

        let serial = write_glb_serial(json, bin_len, &[&other_bin, &image_bin], &prims).unwrap();
        let parallel =
            write_glb_parallel(json, bin_len, &[&other_bin, &image_bin], &prims).unwrap();
        assert_eq!(parallel, serial);

        // Minimal (empty prefixes)
        let mut min_bin_len = 0usize;
        for a in &prims[0].attrs {
            min_bin_len = align4(min_bin_len).unwrap() + a.bytes.len();
        }
        min_bin_len = align4(min_bin_len).unwrap() + prims[0].indices.len();
        let serial_min = write_glb_serial(json, min_bin_len, &[], &prims).unwrap();
        let parallel_min = write_glb_parallel(json, min_bin_len, &[], &prims).unwrap();
        assert_eq!(parallel_min, serial_min);
    }
}
