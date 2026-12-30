//! Rebuild a glTF 2.0 GLB from decoded mesh primitives and optional full scene skeleton.

use crate::codec::DecodedMesh;
use crate::glb::{comp_type_size, f32s, AttrStream, PrimMesh, SceneSkeleton};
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
    min: Option<Vec<f32>>,
    max: Option<Vec<f32>>,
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
    if root
        .get("bufferViews")
        .and_then(Json::as_arr)
        .is_none()
    {
        return Err("scene views");
    }

    let mut bin = Vec::with_capacity(
        scene
            .other_bin
            .len()
            .saturating_add(scene.image_bin.len())
            .saturating_add(16),
    );
    bin.extend_from_slice(&scene.other_bin);
    pad4(&mut bin);
    bin.extend_from_slice(&scene.image_bin);
    pad4(&mut bin);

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
            let bounds = if attr.comp_type == 5126 && attr.count > 0 {
                Some(component_bounds(
                    &attr.bytes,
                    attr.ncomp as usize,
                    attr.count as usize,
                )?)
            } else {
                None
            };

            let new_bv = append_scene_bv(&mut root, &mut bin, &attr.bytes, ARRAY_BUFFER)?;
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
                acc_obj.set_key("min", f32s_to_json_arr(&min));
                acc_obj.set_key("max", f32s_to_json_arr(&max));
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
            let new_bv = append_scene_bv(&mut root, &mut bin, &prim.indices, ELEMENT_ARRAY_BUFFER)?;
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

    let buffers = root
        .get_mut("buffers")
        .and_then(Json::as_arr_mut)
        .ok_or("scene buffers")?;
    if let Some(buf0) = buffers.first_mut() {
        buf0.set_key("byteLength", Json::Num(bin.len() as f64));
    } else {
        buffers.push(Json::Obj(vec![(
            String::from("byteLength"),
            Json::Num(bin.len() as f64),
        )]));
    }

    let mut json_str = String::new();
    write_json(&root, &mut json_str);
    Ok(wrap_glb(json_str.as_bytes(), &bin))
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
    bin: &mut Vec<u8>,
    bytes: &[u8],
    target: u32,
) -> Result<usize, &'static str> {
    pad4(bin);
    let offset = bin.len();
    bin.extend_from_slice(bytes);
    let bvs = root
        .get_mut("bufferViews")
        .and_then(Json::as_arr_mut)
        .ok_or("scene views")?;
    let idx = bvs.len();
    bvs.push(Json::Obj(vec![
        (String::from("buffer"), Json::Num(0.0)),
        (String::from("byteOffset"), Json::Num(offset as f64)),
        (String::from("byteLength"), Json::Num(bytes.len() as f64)),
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
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut prims_json = Vec::new();

    for prim in prims {
        prims_json.push(write_primitive_minimal(
            prim,
            &mut bin,
            &mut views,
            &mut accessors,
        )?);
    }

    let json = assemble_json(&prims_json, &views, &accessors, bin.len());
    Ok(wrap_glb(json.as_bytes(), &bin))
}

fn write_primitive_minimal(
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
    bin: &mut Vec<u8>,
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
    let (min, max) = if attr.comp_type == 5126 && attr.count > 0 {
        let (lo, hi) = component_bounds(&attr.bytes, attr.ncomp as usize, attr.count as usize)?;
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };
    let view = append_view(bin, &attr.bytes, ARRAY_BUFFER, views);
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: attr.comp_type,
        count: attr.count,
        ty,
        normalized: attr.normalized,
        min,
        max,
    });
    Ok(acc)
}

fn push_indices(
    prim: &PrimMesh,
    bin: &mut Vec<u8>,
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
    let view = append_view(bin, &prim.indices, ELEMENT_ARRAY_BUFFER, views);
    let acc = accessors.len();
    accessors.push(Accessor {
        view,
        component_type: prim.index_comp_type,
        count: prim.index_count,
        ty: "SCALAR",
        normalized: false,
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
    if acc.normalized {
        s.push_str(",\"normalized\":true");
    }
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
