//! SMP3 container framing: 28-byte header, independent per-stream mesh section,
//! and optional scene/GLB-skeleton section.

use crate::attr_codec::{decode_attr, encode_attr, libm_sqrt};
use crate::glb::{
    comp_type_size, f32s, AttrStream, GlbMesh, PrimBinding, PrimMesh, SceneSkeleton,
};
use crate::index_codec::{build_pred_plan, decode_indices, encode_indices};
use crate::int_codec::{
    read_u16_le, read_u32_le, read_u64_le, write_u16_le, write_u32_le, write_u64_le, MAX_ELEMS,
};
use crate::rans::{decode_rans4, encode_rans4};
use alloc::string::String;
use alloc::vec::Vec;

/// Public wire magic. Decoder accepts only this format.
pub const MAGIC: &[u8; 4] = b"SMP3";
pub const VERSION: u8 = 1;
pub const FLAG_HAS_SCENE: u8 = 1;
pub const HEADER_LEN: usize = 28;

const ATTR_NORMALIZED: u8 = 1;
const MAX_SCENE_BYTES: usize = MAX_ELEMS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpHeader {
    pub version: u8,
    pub flags: u8,
    pub nprims: u32,
    pub mesh_len: u64,
    pub scene_len: u64,
}

impl SmpHeader {
    pub fn has_scene(&self) -> bool {
        (self.flags & FLAG_HAS_SCENE) != 0
    }
}

#[derive(Clone, Debug)]
pub struct DecodedMesh {
    pub prims: Vec<PrimMesh>,
    pub scene: Option<SceneSkeleton>,
}

#[derive(Clone, Debug, Default)]
pub struct QuantError {
    pub max_pos_m: f32,
    pub max_normal_deg: f32,
    pub max_attr_abs: f32,
    pub counts_ok: bool,
    pub indices_ok: bool,
    pub int_attrs_ok: bool,
}

pub fn read_header(bytes: &[u8]) -> Result<SmpHeader, &'static str> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != MAGIC {
        return Err("magic");
    }
    let version = bytes[4];
    if version != VERSION {
        return Err("version");
    }
    let flags = bytes[5];
    if (flags & !FLAG_HAS_SCENE) != 0 {
        return Err("flags");
    }
    let mut i = 6usize;
    let reserved = read_u16_le(bytes, &mut i)?;
    if reserved != 0 {
        return Err("reserved");
    }
    let nprims = read_u32_le(bytes, &mut i)?;
    let mesh_len = read_u64_le(bytes, &mut i)?;
    let scene_len = read_u64_le(bytes, &mut i)?;
    if (flags & FLAG_HAS_SCENE) == 0 && scene_len != 0 {
        return Err("scene len");
    }
    let mesh_len_u = usize::try_from(mesh_len).map_err(|_| "mesh len")?;
    let scene_len_u = usize::try_from(scene_len).map_err(|_| "scene len")?;
    let total = HEADER_LEN
        .checked_add(mesh_len_u)
        .and_then(|v| v.checked_add(scene_len_u))
        .ok_or("smp len")?;
    if total != bytes.len() {
        return Err("smp len");
    }
    Ok(SmpHeader {
        version,
        flags,
        nprims,
        mesh_len,
        scene_len,
    })
}

pub fn encode(mesh: &GlbMesh) -> Result<Vec<u8>, &'static str> {
    let nprims = u32::try_from(mesh.prims.len()).map_err(|_| "nprims")?;
    let mut mesh_sec = Vec::new();
    for prim in &mesh.prims {
        if prim.mode > 6 {
            return Err("mode");
        }
        if prim.attrs.is_empty() || prim.attrs.len() > 255 {
            return Err("nattr");
        }
        let idx_ct_u16 = u16::try_from(prim.index_comp_type).map_err(|_| "ict")?;
        let expect_idx_bytes = if prim.index_comp_type == 0 {
            if prim.index_count != 0 {
                return Err("idx count");
            }
            0usize
        } else {
            let w = match prim.index_comp_type {
                5121 => 1usize,
                5123 => 2,
                5125 => 4,
                _ => return Err("ict"),
            };
            (prim.index_count as usize)
                .checked_mul(w)
                .ok_or("idx overflow")?
        };
        if prim.indices.len() != expect_idx_bytes {
            return Err("idx bytes");
        }
        let (idx_codec, idx_payload) =
            encode_indices(&prim.indices, prim.index_comp_type, prim.mode)?;
        let idx_u32s = if prim.index_count > 0 && prim.mode == 4 {
            crate::glb::u32s_from_indices(&prim.indices, prim.index_comp_type)?
        } else {
            Vec::new()
        };
        let pred_plan = if prim.mode == 4 && !idx_u32s.is_empty() {
            build_pred_plan(&idx_u32s, prim.vertex_count)
        } else {
            None
        };

        write_u32_le(&mut mesh_sec, prim.vertex_count);
        write_u32_le(&mut mesh_sec, prim.index_count);
        write_u16_le(&mut mesh_sec, idx_ct_u16);
        mesh_sec.push(prim.mode as u8);
        mesh_sec.push(prim.attrs.len() as u8);
        mesh_sec.push(idx_codec);
        write_u32_le(
            &mut mesh_sec,
            u32::try_from(idx_payload.len()).map_err(|_| "idx payload len")?,
        );
        mesh_sec.extend_from_slice(&idx_payload);

        for attr in &prim.attrs {
            let name = attr.name.as_bytes();
            if name.is_empty() || name.len() > 255 {
                return Err("name");
            }
            if attr.count != prim.vertex_count {
                return Err("attr count mismatch");
            }
            let ct_u16 = u16::try_from(attr.comp_type).map_err(|_| "ctype")?;
            let _ = comp_type_size(attr.comp_type)?;
            let (attr_codec, attr_payload) = encode_attr(attr, pred_plan.as_ref())?;
            mesh_sec.push(name.len() as u8);
            mesh_sec.extend_from_slice(name);
            write_u16_le(&mut mesh_sec, ct_u16);
            mesh_sec.push(attr.ncomp);
            mesh_sec.push(if attr.normalized { ATTR_NORMALIZED } else { 0 });
            mesh_sec.push(attr_codec);
            write_u32_le(
                &mut mesh_sec,
                u32::try_from(attr_payload.len()).map_err(|_| "attr payload len")?,
            );
            mesh_sec.extend_from_slice(&attr_payload);
        }
    }

    let mut scene_sec = Vec::new();
    let flags = if let Some(scene) = &mesh.scene {
        encode_scene_section(scene, &mesh.prims, &mut scene_sec)?;
        FLAG_HAS_SCENE
    } else {
        0
    };

    let mut out = Vec::with_capacity(HEADER_LEN + mesh_sec.len() + scene_sec.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(flags);
    write_u16_le(&mut out, 0);
    write_u32_le(&mut out, nprims);
    write_u64_le(&mut out, mesh_sec.len() as u64);
    write_u64_le(&mut out, scene_sec.len() as u64);
    out.extend_from_slice(&mesh_sec);
    out.extend_from_slice(&scene_sec);
    Ok(out)
}

/// Fast engine decode path: decodes ONLY the Mesh Section (`bytes[28 .. 28 + mesh_len]`)
/// and skips JSON, images, skins, and animations.
pub fn decode(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let hdr = read_header(bytes)?;
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let prims = decode_mesh_section(&bytes[HEADER_LEN..mesh_end], hdr.nprims as usize)?;
    Ok(DecodedMesh { prims, scene: None })
}

/// Full decode path: decodes both the Mesh Section and optional Scene Section for `unpack_glb`.
pub fn decode_with_scene(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let hdr = read_header(bytes)?;
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let prims = decode_mesh_section(&bytes[HEADER_LEN..mesh_end], hdr.nprims as usize)?;
    let scene = if hdr.has_scene() {
        Some(decode_scene_section(&bytes[mesh_end..], &prims)?)
    } else {
        None
    };
    Ok(DecodedMesh { prims, scene })
}

fn decode_mesh_section(mesh_bytes: &[u8], nprims: usize) -> Result<Vec<PrimMesh>, &'static str> {
    // Each primitive header is at least 17 bytes.
    if nprims > mesh_bytes.len() / 17 {
        return Err("nprims");
    }
    let mut i = 0usize;
    let mut prims = Vec::with_capacity(nprims);
    for _ in 0..nprims {
        let vertex_count = read_u32_le(mesh_bytes, &mut i)?;
        let index_count = read_u32_le(mesh_bytes, &mut i)?;
        let index_comp_type = read_u16_le(mesh_bytes, &mut i)? as u32;
        if i + 3 > mesh_bytes.len() {
            return Err("prim hdr");
        }
        let mode = mesh_bytes[i] as u32;
        i += 1;
        if mode > 6 {
            return Err("mode");
        }
        let nattr = mesh_bytes[i] as usize;
        i += 1;
        if nattr == 0 {
            return Err("no attrs");
        }
        let idx_codec = mesh_bytes[i];
        i += 1;
        let idx_plen = read_u32_le(mesh_bytes, &mut i)? as usize;
        let idx_end = i.checked_add(idx_plen).ok_or("idx payload")?;
        if idx_end > mesh_bytes.len() {
            return Err("idx payload");
        }
        let (indices, idx_u32s) =
            decode_indices(idx_codec, &mesh_bytes[i..idx_end], index_comp_type, index_count)?;
        i = idx_end;

        let pred_plan = if mode == 4 && !idx_u32s.is_empty() {
            build_pred_plan(&idx_u32s, vertex_count)
        } else {
            None
        };

        let mut attrs = Vec::with_capacity(nattr);
        for _ in 0..nattr {
            if i >= mesh_bytes.len() {
                return Err("attr hdr");
            }
            let nlen = mesh_bytes[i] as usize;
            i += 1;
            if nlen == 0 {
                return Err("name");
            }
            let name_end = i.checked_add(nlen).ok_or("attr hdr")?;
            if name_end > mesh_bytes.len() {
                return Err("attr hdr");
            }
            let name = String::from_utf8(mesh_bytes[i..name_end].to_vec()).map_err(|_| "name utf8")?;
            i = name_end;
            let comp_type = read_u16_le(mesh_bytes, &mut i)? as u32;
            if i + 3 > mesh_bytes.len() {
                return Err("attr hdr");
            }
            let ncomp = mesh_bytes[i];
            i += 1;
            let attr_flags = mesh_bytes[i];
            i += 1;
            if (attr_flags & !ATTR_NORMALIZED) != 0 {
                return Err("attr flags");
            }
            let normalized = (attr_flags & ATTR_NORMALIZED) != 0;
            let attr_codec = mesh_bytes[i];
            i += 1;
            let attr_plen = read_u32_le(mesh_bytes, &mut i)? as usize;
            let attr_end = i.checked_add(attr_plen).ok_or("attr payload")?;
            if attr_end > mesh_bytes.len() {
                return Err("attr payload");
            }
            let raw = decode_attr(
                attr_codec,
                &mesh_bytes[i..attr_end],
                comp_type,
                ncomp,
                vertex_count,
                pred_plan.as_ref(),
            )?;
            i = attr_end;
            attrs.push(AttrStream {
                name,
                comp_type,
                ncomp,
                normalized,
                count: vertex_count,
                bytes: raw,
            });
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
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(prims)
}

fn compress_optional_rans4(raw: &[u8]) -> (u8, Vec<u8>) {
    if raw.len() >= 64 {
        let comp = encode_rans4(raw);
        if comp.len() < raw.len() {
            return (1, comp);
        }
    }
    (0, raw.to_vec())
}

fn decompress_optional_rans4(
    codec: u8,
    comp: &[u8],
    raw_len: usize,
) -> Result<Vec<u8>, &'static str> {
    if raw_len > MAX_SCENE_BYTES {
        return Err("scene overflow");
    }
    match codec {
        0 => {
            if comp.len() != raw_len {
                return Err("scene raw len");
            }
            Ok(comp.to_vec())
        }
        1 => decode_rans4(comp, raw_len),
        _ => Err("scene codec"),
    }
}

fn encode_scene_section(
    scene: &SceneSkeleton,
    prims: &[PrimMesh],
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if scene.bindings.len() != prims.len() {
        return Err("scene bindings");
    }
    let json_raw_len = u32::try_from(scene.template_json.len()).map_err(|_| "scene json len")?;
    let (json_codec, json_comp) = compress_optional_rans4(&scene.template_json);
    write_u32_le(out, json_raw_len);
    out.push(json_codec);
    write_u32_le(
        out,
        u32::try_from(json_comp.len()).map_err(|_| "scene json len")?,
    );
    out.extend_from_slice(&json_comp);

    for (prim, bind) in prims.iter().zip(scene.bindings.iter()) {
        if bind.attr_accs.len() != prim.attrs.len() {
            return Err("scene bindings");
        }
        write_u32_le(out, bind.idx_acc);
        for &acc in &bind.attr_accs {
            write_u32_le(out, acc);
        }
    }

    let other_raw_len = u32::try_from(scene.other_bin.len()).map_err(|_| "other bin len")?;
    let (other_codec, other_comp) = compress_optional_rans4(&scene.other_bin);
    out.push(other_codec);
    write_u32_le(out, other_raw_len);
    write_u32_le(
        out,
        u32::try_from(other_comp.len()).map_err(|_| "other bin len")?,
    );
    out.extend_from_slice(&other_comp);

    write_u32_le(
        out,
        u32::try_from(scene.image_bin.len()).map_err(|_| "image bin len")?,
    );
    out.extend_from_slice(&scene.image_bin);
    Ok(())
}

fn decode_scene_section(
    scene_bytes: &[u8],
    prims: &[PrimMesh],
) -> Result<SceneSkeleton, &'static str> {
    let mut i = 0usize;
    let json_raw_len = read_u32_le(scene_bytes, &mut i)? as usize;
    if i >= scene_bytes.len() {
        return Err("scene hdr");
    }
    let json_codec = scene_bytes[i];
    i += 1;
    let json_comp_len = read_u32_le(scene_bytes, &mut i)? as usize;
    let json_end = i.checked_add(json_comp_len).ok_or("scene json")?;
    if json_end > scene_bytes.len() {
        return Err("scene json");
    }
    let template_json =
        decompress_optional_rans4(json_codec, &scene_bytes[i..json_end], json_raw_len)?;
    i = json_end;

    let mut bindings = Vec::with_capacity(prims.len());
    for prim in prims {
        let idx_acc = read_u32_le(scene_bytes, &mut i)?;
        let mut attr_accs = Vec::with_capacity(prim.attrs.len());
        for _ in 0..prim.attrs.len() {
            attr_accs.push(read_u32_le(scene_bytes, &mut i)?);
        }
        bindings.push(PrimBinding { idx_acc, attr_accs });
    }

    if i >= scene_bytes.len() {
        return Err("scene other");
    }
    let other_codec = scene_bytes[i];
    i += 1;
    let other_raw_len = read_u32_le(scene_bytes, &mut i)? as usize;
    let other_comp_len = read_u32_le(scene_bytes, &mut i)? as usize;
    let other_end = i.checked_add(other_comp_len).ok_or("scene other")?;
    if other_end > scene_bytes.len() {
        return Err("scene other");
    }
    let other_bin =
        decompress_optional_rans4(other_codec, &scene_bytes[i..other_end], other_raw_len)?;
    i = other_end;

    let image_len = read_u32_le(scene_bytes, &mut i)? as usize;
    let image_end = i.checked_add(image_len).ok_or("scene image")?;
    if image_end != scene_bytes.len() {
        return Err("scene trailing");
    }
    let image_bin = scene_bytes[i..image_end].to_vec();

    Ok(SceneSkeleton {
        template_json,
        bindings,
        other_bin,
        image_bin,
    })
}

pub fn compare_quant(orig: &GlbMesh, decoded: &DecodedMesh) -> Result<QuantError, &'static str> {
    let mut err = QuantError {
        counts_ok: true,
        indices_ok: true,
        int_attrs_ok: true,
        ..QuantError::default()
    };
    if orig.prims.len() != decoded.prims.len() {
        err.counts_ok = false;
        return Ok(err);
    }
    for (a, b) in orig.prims.iter().zip(decoded.prims.iter()) {
        if a.vertex_count != b.vertex_count
            || a.index_count != b.index_count
            || a.index_comp_type != b.index_comp_type
            || a.mode != b.mode
            || a.attrs.len() != b.attrs.len()
        {
            err.counts_ok = false;
        }
        if a.indices != b.indices {
            err.indices_ok = false;
        }
        for (x, y) in a.attrs.iter().zip(b.attrs.iter()) {
            if x.name != y.name
                || x.comp_type != y.comp_type
                || x.ncomp != y.ncomp
                || x.normalized != y.normalized
                || x.count != y.count
            {
                err.counts_ok = false;
                continue;
            }
            if x.comp_type != 5126 {
                if x.bytes != y.bytes {
                    err.int_attrs_ok = false;
                }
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
            if x.name == "NORMAL" && x.ncomp == 3 {
                let n = x.count as usize;
                for i in 0..n {
                    let deg = normal_angle_deg(
                        [fa[i * 3], fa[i * 3 + 1], fa[i * 3 + 2]],
                        [fb[i * 3], fb[i * 3 + 1], fb[i * 3 + 2]],
                    );
                    if deg > err.max_normal_deg {
                        err.max_normal_deg = deg;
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

fn asin_unit_f32(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    if u <= 0.5 {
        let u2 = u * u;
        u * (1.0
            + u2 * (1.0 / 6.0
                + u2 * (3.0 / 40.0 + u2 * (5.0 / 112.0 + u2 * (35.0 / 1152.0)))))
    } else {
        let v = libm_sqrt(0.5 * (1.0 - u));
        let v2 = v * v;
        let av = v
            * (1.0
                + v2 * (1.0 / 6.0
                    + v2 * (3.0 / 40.0 + v2 * (5.0 / 112.0 + v2 * (35.0 / 1152.0)))));
        core::f32::consts::FRAC_PI_2 - 2.0 * av
    }
}

fn normal_angle_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    let la = libm_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    let lb = libm_sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if la <= 0.0 || lb <= 0.0 {
        return 0.0;
    }
    let dx = a[0] / la - b[0] / lb;
    let dy = a[1] / la - b[1] / lb;
    let dz = a[2] / la - b[2] / lb;
    let d = libm_sqrt(dx * dx + dy * dy + dz * dz);
    2.0 * asin_unit_f32(0.5 * d) * (180.0 / core::f32::consts::PI)
}
