//! SMP4 container framing: 32-byte CRC32C-protected header, independent
//! per-primitive mesh section, and optional Recoil-compressed scene/GLB-skeleton section.

#[cfg(any(feature = "parallel", feature = "std"))]
use crate::attr_codec::{finish_attr_decode, prepare_attr_decode_with_par, PreparedAttr};
#[cfg(feature = "parallel")]
use crate::attr_codec::finish_attr_decode_quantized;
use crate::attr_codec::{
    decode_attr_quantized_with_par, decode_attr_with_par, encode_attr_with_options, libm_sqrt,
    AttrEncodeOptions, GlobalGridAabb, NormalPrecision, ATTR_INT_DELTA, ATTR_OCT_NORMAL,
    ATTR_QUANT16_PALETTE, ATTR_QUANT16_PARALLELOGRAM, ATTR_QUANT16_PARA_DECORR,
};
pub use crate::attr_codec::QuantizedAttrData;
use crate::glb::{
    comp_type_size, f32s, u32s_from_indices, AttrStream, GlbMesh, PrimBinding, PrimMesh,
    SceneSkeleton,
};
use crate::gpu_meshlet::{
    build_gpu_meshlets, decode_gpu_meshlet_pack, encode_gpu_meshlet_pack, GpuMeshletPack,
};
use crate::index_codec::{
    build_pred_plan, encode_indices_with_options, finish_indices_with_plan,
    prepare_indices_decode_with_par, triangles_winding_equal, IndexMode, IndexPlanMode,
};
use crate::int_codec::{
    read_u16_le, read_u32_le, read_u64_le, write_u16_le, write_u32_le, write_u64_le, MAX_ELEMS,
};
use crate::rans::{decode_rans_recoil, encode_rans_recoil, RecoilConfig};
use alloc::string::String;
use alloc::vec::Vec;

/// Public wire magic. Decoder accepts only `SMP4` version 1.
pub const MAGIC: &[u8; 4] = b"SMP4";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 32;

pub const FLAG_HAS_SCENE: u8 = 1 << 0;
pub const FLAG_SCENE_JSON_COMPRESSED: u8 = 1 << 1;
pub const FLAG_GLOBAL_GRID: u8 = 1 << 2;
pub const FLAG_RECOIL_SPLITS: u8 = 1 << 3;
pub const FLAG_GPU_MESHLETS: u8 = 1 << 4;
const ALL_FLAGS: u8 = FLAG_HAS_SCENE
    | FLAG_SCENE_JSON_COMPRESSED
    | FLAG_GLOBAL_GRID
    | FLAG_RECOIL_SPLITS
    | FLAG_GPU_MESHLETS;

const ATTR_NORMALIZED: u8 = 1;
const MAX_SCENE_BYTES: usize = MAX_ELEMS;

/// Default aggregate decoded-memory budget across a single `SMP4` decode call (`512 MiB`).
pub const MAX_DECODE_BYTES: usize = 512 * 1024 * 1024;

/// Castagnoli CRC32C lookup table (polynomial `0x82F6_3B78`, reflected).
static CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute CRC32C (Castagnoli) over `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Encoding profile and feature options for `SMP4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Uniform quantization bit depth for `POSITION` (`12..=16`, default `16`).
    pub pos_bits: u8,
    /// Octahedral normal precision (`Bits8` or `Bits10`, default `Bits10`).
    pub normal_precision: NormalPrecision,
    /// Triangle index coding mode (`Auto`, `Meshlets`, or `FifoOnly`).
    pub index_mode: IndexMode,
    /// When `true`, quantize `POSITION` across all primitives onto one shared scene-wide AABB lattice.
    pub global_grid: bool,
    /// Recoil rANS split configuration (`0` = auto, or `1 | 4 | 8 | 16`).
    pub recoil: RecoilConfig,
    /// When `true` (default), compress glTF template JSON and non-image `other_bin` with Recoil rANS.
    pub compress_scene_json: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            pos_bits: 16,
            normal_precision: NormalPrecision::Bits10,
            index_mode: IndexMode::Auto,
            global_grid: false,
            recoil: RecoilConfig::auto(),
            compress_scene_json: true,
        }
    }
}

/// Decoded 32-byte `SMP4` container header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpHeader {
    pub version: u8,
    pub flags: u8,
    pub pos_bits: u8,
    pub normal_bits: u8,
    pub nprims: u32,
    pub mesh_len: u64,
    pub scene_len: u64,
    pub header_crc32: u32,
}

/// Alias for [`SmpHeader`].
pub type HeaderInfo = SmpHeader;

/// Alias for [`PrimMesh`] returned by zero-rebuild primitive buffer decoding.
pub type DecodedPrimBuffers = PrimMesh;

impl SmpHeader {
    pub const fn has_scene(&self) -> bool {
        (self.flags & FLAG_HAS_SCENE) != 0
    }

    pub const fn scene_json_compressed(&self) -> bool {
        (self.flags & FLAG_SCENE_JSON_COMPRESSED) != 0
    }

    pub const fn global_grid(&self) -> bool {
        (self.flags & FLAG_GLOBAL_GRID) != 0
    }

    pub const fn recoil_splits(&self) -> bool {
        (self.flags & FLAG_RECOIL_SPLITS) != 0
    }

    pub const fn gpu_meshlets(&self) -> bool {
        (self.flags & FLAG_GPU_MESHLETS) != 0
    }
}

#[derive(Clone, Debug)]
pub struct DecodedMesh {
    pub prims: Vec<PrimMesh>,
    pub scene: Option<SceneSkeleton>,
}

/// Decoded quantized mesh returned by [`decode_quantized`] for GPU compute unpack.
#[derive(Clone, Debug)]
pub struct QuantizedMesh {
    pub prims: Vec<QuantizedPrim>,
}

/// Decoded quantized primitive with raw indices and per-attribute quantized planes.
#[derive(Clone, Debug)]
pub struct QuantizedPrim {
    pub vertex_count: u32,
    pub index_count: u32,
    pub index_comp_type: u32,
    pub mode: u32,
    pub indices: Vec<u8>,
    pub attrs: Vec<QuantizedAttr>,
}

/// Decoded quantized attribute metadata and compact quantized payload.
#[derive(Clone, Debug)]
pub struct QuantizedAttr {
    pub name: String,
    pub comp_type: u32,
    pub ncomp: u8,
    pub normalized: bool,
    pub count: u32,
    pub data: QuantizedAttrData,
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

/// Parse and validate the 32-byte `SMP4` header (including CRC32C and length bounds).
pub fn read_header(bytes: &[u8]) -> Result<SmpHeader, &'static str> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != MAGIC {
        return Err("magic");
    }
    let stored_crc = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    let calc_crc = crc32c(&bytes[0..28]);
    if stored_crc != calc_crc {
        return Err("header crc");
    }

    let version = bytes[4];
    if version != VERSION {
        return Err("version");
    }
    let flags = bytes[5];
    if (flags & !ALL_FLAGS) != 0 {
        return Err("flags");
    }
    let pos_bits = bytes[6];
    let min_pos_bits = if (flags & FLAG_GPU_MESHLETS) != 0 {
        8
    } else {
        12
    };
    if !(min_pos_bits..=16).contains(&pos_bits) {
        return Err("pos bits");
    }
    let normal_bits = bytes[7];
    if normal_bits != 8 && normal_bits != 10 {
        return Err("normal bits");
    }

    let mut i = 8usize;
    let nprims = read_u32_le(bytes, &mut i)?;
    let mesh_len = read_u64_le(bytes, &mut i)?;
    let scene_len = read_u64_le(bytes, &mut i)?;

    if (flags & FLAG_HAS_SCENE) == 0 && scene_len != 0 {
        return Err("scene len");
    }
    if (flags & FLAG_HAS_SCENE) == 0 && (flags & FLAG_SCENE_JSON_COMPRESSED) != 0 {
        return Err("flags");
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
        pos_bits,
        normal_bits,
        nprims,
        mesh_len,
        scene_len,
        header_crc32: stored_crc,
    })
}

/// Alias for [`read_header`] for zero-rebuild metadata inspection.
pub fn decode_smp_header(bytes: &[u8]) -> Result<SmpHeader, &'static str> {
    read_header(bytes)
}

fn compute_global_grid_aabb(prims: &[PrimMesh]) -> Result<Option<GlobalGridAabb>, &'static str> {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut found = false;

    for prim in prims {
        for attr in &prim.attrs {
            if attr.name == "POSITION" && attr.comp_type == 5126 && attr.ncomp == 3 && attr.count > 0
            {
                let expect = (attr.count as usize)
                    .checked_mul(12)
                    .ok_or("attr bytes")?;
                if attr.bytes.len() != expect {
                    return Err("attr bytes");
                }
                for chunk in attr.bytes.chunks_exact(12) {
                    let xyz = [
                        f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                        f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    ];
                    for c in 0..3 {
                        let v = xyz[c];
                        if !v.is_finite() {
                            return Err("non-finite attr");
                        }
                        if v < mn[c] {
                            mn[c] = v;
                        }
                        if v > mx[c] {
                            mx[c] = v;
                        }
                    }
                }
                found = true;
            }
        }
    }

    if found {
        Ok(Some(GlobalGridAabb { min: mn, max: mx }))
    } else {
        Ok(None)
    }
}

/// Encode a parsed GLB mesh with default `SMP4` options.
pub fn encode(mesh: &GlbMesh) -> Result<Vec<u8>, &'static str> {
    encode_with_options(mesh, &EncodeOptions::default())
}

fn encode_prim(
    prim: &PrimMesh,
    opts: &EncodeOptions,
    attr_opts: &AttrEncodeOptions,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if prim.mode > 6 {
        return Err("mode");
    }
    if prim.attrs.is_empty() || prim.attrs.len() > 255 {
        return Err("nattr");
    }
    if (prim.vertex_count as usize) > MAX_ELEMS || (prim.index_count as usize) > MAX_ELEMS {
        return Err("attr overflow");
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

    let (idx_codec, idx_payload, emitted_idx_u32s) = encode_indices_with_options(
        &prim.indices,
        prim.index_comp_type,
        prim.mode,
        opts.index_mode,
        opts.recoil,
    )?;
    if emitted_idx_u32s.iter().any(|&v| v >= prim.vertex_count) {
        return Err("idx range");
    }
    let pred_plan = if prim.mode == 4 && !emitted_idx_u32s.is_empty() {
        build_pred_plan(&emitted_idx_u32s, prim.vertex_count)
    } else {
        None
    };

    write_u32_le(out, prim.vertex_count);
    write_u32_le(out, prim.index_count);
    write_u16_le(out, idx_ct_u16);
    out.push(prim.mode as u8);
    out.push(prim.attrs.len() as u8);
    out.push(idx_codec);
    write_u32_le(
        out,
        u32::try_from(idx_payload.len()).map_err(|_| "idx payload len")?,
    );
    out.extend_from_slice(&idx_payload);

    #[cfg(feature = "parallel")]
    if prim.attrs.len() > 1 && prim.vertex_count >= 4096 {
        use rayon::prelude::*;
        let plan_ref = pred_plan.as_ref();
        let encoded_attrs: Vec<(u16, u8, Vec<u8>)> = prim
            .attrs
            .par_iter()
            .map(|attr| {
                let name = attr.name.as_bytes();
                if name.is_empty() || name.len() > 255 {
                    return Err("name");
                }
                if attr.count != prim.vertex_count {
                    return Err("attr count mismatch");
                }
                let ct_u16 = u16::try_from(attr.comp_type).map_err(|_| "ctype")?;
                let _ = comp_type_size(attr.comp_type)?;
                let (attr_codec, attr_payload) =
                    encode_attr_with_options(attr, plan_ref, attr_opts)?;
                Ok((ct_u16, attr_codec, attr_payload))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        for (attr, (ct_u16, attr_codec, attr_payload)) in prim.attrs.iter().zip(encoded_attrs) {
            let name = attr.name.as_bytes();
            out.push(name.len() as u8);
            out.extend_from_slice(name);
            write_u16_le(out, ct_u16);
            out.push(attr.ncomp);
            out.push(if attr.normalized { ATTR_NORMALIZED } else { 0 });
            out.push(attr_codec);
            write_u32_le(
                out,
                u32::try_from(attr_payload.len()).map_err(|_| "attr payload len")?,
            );
            out.extend_from_slice(&attr_payload);
        }
        return Ok(());
    }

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
        let (attr_codec, attr_payload) =
            encode_attr_with_options(attr, pred_plan.as_ref(), attr_opts)?;
        out.push(name.len() as u8);
        out.extend_from_slice(name);
        write_u16_le(out, ct_u16);
        out.push(attr.ncomp);
        out.push(if attr.normalized { ATTR_NORMALIZED } else { 0 });
        out.push(attr_codec);
        write_u32_le(
            out,
            u32::try_from(attr_payload.len()).map_err(|_| "attr payload len")?,
        );
        out.extend_from_slice(&attr_payload);
    }
    Ok(())
}

/// Encode a parsed GLB mesh with explicit `SMP4` options.
pub fn encode_with_options(mesh: &GlbMesh, opts: &EncodeOptions) -> Result<Vec<u8>, &'static str> {
    if !(12..=16).contains(&opts.pos_bits) {
        return Err("pos bits");
    }
    let normal_bits = opts.normal_precision.bits();
    let nprims = u32::try_from(mesh.prims.len()).map_err(|_| "nprims")?;

    let global_aabb = if opts.global_grid {
        compute_global_grid_aabb(&mesh.prims)?
    } else {
        None
    };

    let attr_opts = AttrEncodeOptions {
        pos_bits: opts.pos_bits,
        normal_precision: opts.normal_precision,
        global_grid: global_aabb,
        recoil: opts.recoil,
    };

    #[cfg(feature = "parallel")]
    let mesh_sec: Vec<u8> = if mesh.prims.len() > 1 {
        use rayon::prelude::*;
        let encoded_prims: Vec<Vec<u8>> = mesh
            .prims
            .par_iter()
            .map(|prim| {
                let mut buf = Vec::new();
                encode_prim(prim, opts, &attr_opts, &mut buf)?;
                Ok(buf)
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let total_len: usize = encoded_prims.iter().map(Vec::len).sum();
        let mut combined = Vec::with_capacity(total_len);
        for buf in encoded_prims {
            combined.extend_from_slice(&buf);
        }
        combined
    } else {
        let mut mesh_sec = Vec::new();
        for prim in &mesh.prims {
            encode_prim(prim, opts, &attr_opts, &mut mesh_sec)?;
        }
        mesh_sec
    };

    #[cfg(not(feature = "parallel"))]
    let mesh_sec: Vec<u8> = {
        let mut mesh_sec = Vec::new();
        for prim in &mesh.prims {
            encode_prim(prim, opts, &attr_opts, &mut mesh_sec)?;
        }
        mesh_sec
    };

    let mut flags = 0u8;
    if opts.global_grid {
        flags |= FLAG_GLOBAL_GRID;
    }
    if opts.recoil.num_splits != 1 {
        flags |= FLAG_RECOIL_SPLITS;
    }

    let mut scene_sec = Vec::new();
    if let Some(scene) = &mesh.scene {
        encode_scene_section(
            scene,
            &mesh.prims,
            opts.compress_scene_json,
            opts.recoil,
            &mut scene_sec,
        )?;
        flags |= FLAG_HAS_SCENE;
        if opts.compress_scene_json {
            flags |= FLAG_SCENE_JSON_COMPRESSED;
        }
    }

    let mut out = Vec::with_capacity(HEADER_LEN + mesh_sec.len() + scene_sec.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(flags);
    out.push(opts.pos_bits);
    out.push(normal_bits);
    write_u32_le(&mut out, nprims);
    write_u64_le(&mut out, mesh_sec.len() as u64);
    write_u64_le(&mut out, scene_sec.len() as u64);
    let hdr_crc = crc32c(&out[0..28]);
    write_u32_le(&mut out, hdr_crc);
    out.extend_from_slice(&mesh_sec);
    out.extend_from_slice(&scene_sec);
    Ok(out)
}

/// Encode all primitives of a [`GlbMesh`] into an `SMP4` container carrying
/// Tier 2 self-contained GPU meshlet packs (`FLAG_GPU_MESHLETS`).
pub fn encode_gpu_meshlets(mesh: &GlbMesh, pos_bits: u8) -> Result<Vec<u8>, &'static str> {
    if !(8..=16).contains(&pos_bits) {
        return Err("pos bits");
    }
    let nprims = u32::try_from(mesh.prims.len()).map_err(|_| "nprims")?;

    let mut mesh_sec = Vec::new();
    for prim in &mesh.prims {
        let pack = build_gpu_meshlets(prim, pos_bits)?;
        let pack_bytes = encode_gpu_meshlet_pack(&pack);
        write_u32_le(
            &mut mesh_sec,
            u32::try_from(pack_bytes.len()).map_err(|_| "meshlet payload len")?,
        );
        mesh_sec.extend_from_slice(&pack_bytes);
    }

    let mut out = Vec::with_capacity(HEADER_LEN + mesh_sec.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(FLAG_GPU_MESHLETS);
    out.push(pos_bits);
    out.push(10);
    write_u32_le(&mut out, nprims);
    write_u64_le(&mut out, mesh_sec.len() as u64);
    write_u64_le(&mut out, 0);
    let hdr_crc = crc32c(&out[0..28]);
    write_u32_le(&mut out, hdr_crc);
    out.extend_from_slice(&mesh_sec);
    Ok(out)
}

/// Decode Tier 2 self-contained GPU meshlet packs from an `SMP4` container written
/// by [`encode_gpu_meshlets`] (`FLAG_GPU_MESHLETS`).
pub fn decode_gpu_meshlets(bytes: &[u8]) -> Result<Vec<GpuMeshletPack>, &'static str> {
    let hdr = read_header(bytes)?;
    if !hdr.gpu_meshlets() {
        return Err("not gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let mesh_bytes = &bytes[HEADER_LEN..mesh_end];
    let nprims = usize::try_from(hdr.nprims).map_err(|_| "nprims")?;
    if nprims > mesh_bytes.len() / 4 {
        return Err("nprims");
    }

    let mut i = 0usize;
    let mut packs = Vec::with_capacity(nprims);
    for _ in 0..nprims {
        let len = usize::try_from(read_u32_le(mesh_bytes, &mut i)?).map_err(|_| "meshlet len")?;
        let end = i.checked_add(len).ok_or("meshlet len")?;
        if end > mesh_bytes.len() {
            return Err("meshlet trunc");
        }
        packs.push(decode_gpu_meshlet_pack(&mesh_bytes[i..end])?);
        i = end;
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(packs)
}

/// Fast engine decode path: decodes ONLY the Mesh Section (`bytes[32 .. 32 + mesh_len]`)
/// and skips JSON, images, skins, and animations.
pub fn decode(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let hdr = read_header(bytes)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let prims = decode_mesh_section(&bytes[HEADER_LEN..mesh_end], hdr.nprims as usize)?;
    Ok(DecodedMesh { prims, scene: None })
}

/// Tier-1 hybrid GPU decode path: decodes ONLY the Mesh Section and stops right
/// after entropy decode and `PredPlan`/delta unwrap (skipping float
/// dequantization/interleaving, octahedral unit-normal decode, and palette
/// vertex gather), returning compact quantized planes ready for GPU compute unpack.
pub fn decode_quantized(bytes: &[u8]) -> Result<QuantizedMesh, &'static str> {
    let hdr = read_header(bytes)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let prims =
        decode_quantized_mesh_section(&bytes[HEADER_LEN..mesh_end], hdr.nprims as usize)?;
    Ok(QuantizedMesh { prims })
}

/// Full decode path: decodes both the Mesh Section and optional Scene Section for `unpack_glb`.
pub fn decode_with_scene(bytes: &[u8]) -> Result<DecodedMesh, &'static str> {
    let hdr = read_header(bytes)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let mesh_bytes = &bytes[HEADER_LEN..mesh_end];
    let nprims = hdr.nprims as usize;
    let mesh_budget = preflight_mesh_budget(mesh_bytes, nprims, MAX_DECODE_BYTES)?;
    let prims = decode_mesh_section(mesh_bytes, nprims)?;
    let scene = if hdr.has_scene() {
        Some(decode_scene_section(
            &bytes[mesh_end..],
            &prims,
            hdr.scene_json_compressed(),
            MAX_DECODE_BYTES.saturating_sub(mesh_budget),
        )?)
    } else {
        None
    };
    Ok(DecodedMesh { prims, scene })
}

/// Pre-index all primitive byte ranges `(start, end)` within an `SMP4` buffer.
///
/// Validates the header and mesh section framing once so repeated calls to
/// [`decode_smp_prim_buffers_at`] decode individual primitives in $O(1)$ without
/// re-checking the header CRC or rescanning earlier primitives.
pub fn index_prim_offsets(smp: &[u8]) -> Result<Vec<(usize, usize)>, &'static str> {
    let hdr = read_header(smp)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let mesh_bytes = &smp[HEADER_LEN..mesh_end];
    let nprims = hdr.nprims as usize;
    if nprims > mesh_bytes.len() / 17 {
        return Err("nprims");
    }
    let mut i = 0usize;
    let mut offsets = Vec::with_capacity(nprims);
    for _ in 0..nprims {
        let start = i;
        skip_prim(mesh_bytes, &mut i)?;
        offsets.push((HEADER_LEN + start, HEADER_LEN + i));
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(offsets)
}

/// Decode a single primitive directly from a pre-indexed byte range `(start, end)`
/// returned by [`index_prim_offsets`].
pub fn decode_smp_prim_buffers_at(
    smp: &[u8],
    start: usize,
    end: usize,
) -> Result<DecodedPrimBuffers, &'static str> {
    if start > end || end > smp.len() {
        return Err("prim range");
    }
    let slice = &smp[start..end];
    let _ = preflight_mesh_budget(slice, 1, MAX_DECODE_BYTES)?;
    let mut pos = 0usize;
    let prim = decode_prim(slice, &mut pos, true)?;
    if pos != slice.len() {
        return Err("mesh trailing");
    }
    Ok(prim)
}

/// Zero-rebuild random-access primitive decoder: skips earlier primitives in O(1)
/// per primitive and decodes only primitive `prim_idx`.
pub fn decode_smp_prim_buffers(bytes: &[u8], prim_idx: u32) -> Result<PrimMesh, &'static str> {
    let hdr = read_header(bytes)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    if prim_idx >= hdr.nprims {
        return Err("prim index");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let mesh_bytes = &bytes[HEADER_LEN..mesh_end];
    let nprims = hdr.nprims as usize;
    if nprims > mesh_bytes.len() / 17 {
        return Err("nprims");
    }
    let mut i = 0usize;
    let target = prim_idx as usize;
    for p in 0..=target {
        if p < target {
            skip_prim(mesh_bytes, &mut i)?;
        } else {
            let start = i;
            let mut end = i;
            skip_prim(mesh_bytes, &mut end)?;
            let _ = preflight_mesh_budget(&mesh_bytes[start..end], 1, MAX_DECODE_BYTES)?;
            return decode_prim(mesh_bytes, &mut i, true);
        }
    }
    Err("prim index")
}

fn skip_prim(mesh_bytes: &[u8], i: &mut usize) -> Result<(), &'static str> {
    let _vertex_count = read_u32_le(mesh_bytes, i)?;
    let _index_count = read_u32_le(mesh_bytes, i)?;
    let _index_comp_type = read_u16_le(mesh_bytes, i)?;
    if *i + 3 > mesh_bytes.len() {
        return Err("prim hdr");
    }
    let mode = mesh_bytes[*i] as u32;
    *i += 1;
    if mode > 6 {
        return Err("mode");
    }
    let nattr = mesh_bytes[*i] as usize;
    *i += 1;
    if nattr == 0 {
        return Err("no attrs");
    }
    let _idx_codec = mesh_bytes[*i];
    *i += 1;
    let idx_plen = read_u32_le(mesh_bytes, i)? as usize;
    let idx_end = i.checked_add(idx_plen).ok_or("idx payload")?;
    if idx_end > mesh_bytes.len() {
        return Err("idx payload");
    }
    *i = idx_end;

    for _ in 0..nattr {
        if *i >= mesh_bytes.len() {
            return Err("attr hdr");
        }
        let nlen = mesh_bytes[*i] as usize;
        *i += 1;
        if nlen == 0 {
            return Err("name");
        }
        let name_end = i.checked_add(nlen).ok_or("attr hdr")?;
        if name_end > mesh_bytes.len() {
            return Err("attr hdr");
        }
        *i = name_end;
        let _comp_type = read_u16_le(mesh_bytes, i)?;
        if *i + 3 > mesh_bytes.len() {
            return Err("attr hdr");
        }
        *i += 3; // ncomp, attr_flags, attr_codec
        let attr_plen = read_u32_le(mesh_bytes, i)? as usize;
        let attr_end = i.checked_add(attr_plen).ok_or("attr payload")?;
        if attr_end > mesh_bytes.len() {
            return Err("attr payload");
        }
        *i = attr_end;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PredPlanKind {
    None,
    NeighborOnly,
    Full,
}

impl PredPlanKind {
    #[inline]
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Full, _) | (_, Self::Full) => Self::Full,
            (Self::NeighborOnly, _) | (_, Self::NeighborOnly) => Self::NeighborOnly,
            _ => Self::None,
        }
    }
}

#[inline]
fn attr_pred_plan_kind(attr_codec: u8, payload: &[u8]) -> PredPlanKind {
    match attr_codec {
        ATTR_QUANT16_PARALLELOGRAM | ATTR_QUANT16_PARA_DECORR => PredPlanKind::Full,
        ATTR_QUANT16_PALETTE | ATTR_INT_DELTA => PredPlanKind::NeighborOnly,
        ATTR_OCT_NORMAL => match payload.get(1) {
            Some(&0) => PredPlanKind::None,
            Some(&1) => PredPlanKind::NeighborOnly,
            _ => PredPlanKind::Full,
        },
        _ => PredPlanKind::None,
    }
}

struct AttrSlice<'a> {
    name: String,
    comp_type: u32,
    ncomp: u8,
    normalized: bool,
    attr_codec: u8,
    payload: &'a [u8],
    plan_kind: PredPlanKind,
}

struct ParsedPrim<'a> {
    vertex_count: u32,
    index_count: u32,
    index_comp_type: u32,
    mode: u32,
    idx_codec: u8,
    idx_payload: &'a [u8],
    attr_slices: Vec<AttrSlice<'a>>,
    plan_mode: IndexPlanMode,
}

fn parse_prim_slices<'a>(
    mesh_bytes: &'a [u8],
    i: &mut usize,
) -> Result<ParsedPrim<'a>, &'static str> {
    let vertex_count = read_u32_le(mesh_bytes, i)?;
    let index_count = read_u32_le(mesh_bytes, i)?;
    if (vertex_count as usize) > MAX_ELEMS || (index_count as usize) > MAX_ELEMS {
        return Err("attr overflow");
    }
    let index_comp_type = read_u16_le(mesh_bytes, i)? as u32;
    if *i + 3 > mesh_bytes.len() {
        return Err("prim hdr");
    }
    let mode = mesh_bytes[*i] as u32;
    *i += 1;
    if mode > 6 {
        return Err("mode");
    }
    let nattr = mesh_bytes[*i] as usize;
    *i += 1;
    if nattr == 0 {
        return Err("no attrs");
    }
    let idx_codec = mesh_bytes[*i];
    *i += 1;
    let idx_plen = read_u32_le(mesh_bytes, i)? as usize;
    let idx_end = i.checked_add(idx_plen).ok_or("idx payload")?;
    if idx_end > mesh_bytes.len() {
        return Err("idx payload");
    }
    let idx_payload = &mesh_bytes[*i..idx_end];
    *i = idx_end;

    let mut attr_slices = Vec::with_capacity(nattr);
    let mut prim_plan_kind = PredPlanKind::None;
    for _ in 0..nattr {
        if *i >= mesh_bytes.len() {
            return Err("attr hdr");
        }
        let nlen = mesh_bytes[*i] as usize;
        *i += 1;
        if nlen == 0 {
            return Err("name");
        }
        let name_end = i.checked_add(nlen).ok_or("attr hdr")?;
        if name_end > mesh_bytes.len() {
            return Err("attr hdr");
        }
        let name = core::str::from_utf8(&mesh_bytes[*i..name_end])
            .map(String::from)
            .map_err(|_| "name utf8")?;
        *i = name_end;
        let comp_type = read_u16_le(mesh_bytes, i)? as u32;
        if *i + 3 > mesh_bytes.len() {
            return Err("attr hdr");
        }
        let ncomp = mesh_bytes[*i];
        *i += 1;
        let attr_flags = mesh_bytes[*i];
        *i += 1;
        if (attr_flags & !ATTR_NORMALIZED) != 0 {
            return Err("attr flags");
        }
        let normalized = (attr_flags & ATTR_NORMALIZED) != 0;
        let attr_codec = mesh_bytes[*i];
        *i += 1;
        let attr_plen = read_u32_le(mesh_bytes, i)? as usize;
        let attr_end = i.checked_add(attr_plen).ok_or("attr payload")?;
        if attr_end > mesh_bytes.len() {
            return Err("attr payload");
        }
        let payload = &mesh_bytes[*i..attr_end];
        *i = attr_end;
        let plan_kind = attr_pred_plan_kind(attr_codec, payload);
        prim_plan_kind = prim_plan_kind.merge(plan_kind);
        attr_slices.push(AttrSlice {
            name,
            comp_type,
            ncomp,
            normalized,
            attr_codec,
            payload,
            plan_kind,
        });
    }

    let plan_mode = if mode == 4 && index_count > 0 {
        match prim_plan_kind {
            PredPlanKind::None => IndexPlanMode::None,
            PredPlanKind::NeighborOnly => IndexPlanMode::Neighbor,
            PredPlanKind::Full => IndexPlanMode::Full,
        }
    } else {
        IndexPlanMode::None
    };
    Ok(ParsedPrim {
        vertex_count,
        index_count,
        index_comp_type,
        mode,
        idx_codec,
        idx_payload,
        attr_slices,
        plan_mode,
    })
}

#[cfg(feature = "parallel")]
#[allow(clippy::large_enum_variant)]
enum Stage1Attr<'a> {
    Done(AttrStream),
    Pending {
        name: String,
        comp_type: u32,
        ncomp: u8,
        normalized: bool,
        prep: PreparedAttr<'a>,
    },
}

#[cfg(feature = "parallel")]
#[allow(clippy::large_enum_variant)]
enum Stage1QuantAttr<'a> {
    Done(QuantizedAttr),
    Pending {
        name: String,
        comp_type: u32,
        ncomp: u8,
        normalized: bool,
        prep: PreparedAttr<'a>,
    },
}

#[cfg(feature = "parallel")]
fn decode_idx_and_plan_fused(
    parsed: &ParsedPrim<'_>,
) -> Result<(Vec<u8>, Option<crate::index_codec::PredPlan>), &'static str> {
    let prep_idx = prepare_indices_decode_with_par(
        parsed.idx_codec,
        parsed.idx_payload,
        parsed.index_comp_type,
        parsed.index_count,
        false,
    )?;
    finish_indices_with_plan(prep_idx, parsed.vertex_count, parsed.plan_mode)
}

fn decode_prim(
    mesh_bytes: &[u8],
    i: &mut usize,
    allow_parallel: bool,
) -> Result<PrimMesh, &'static str> {
    let parsed = parse_prim_slices(mesh_bytes, i)?;
    let vertex_count = parsed.vertex_count;
    let index_count = parsed.index_count;
    let index_comp_type = parsed.index_comp_type;
    let mode = parsed.mode;

    #[cfg(feature = "parallel")]
    if allow_parallel && vertex_count >= 4096 {
        use rayon::prelude::*;

        let has_indices =
            index_count > 0 && parsed.idx_codec != crate::index_codec::IDX_EMPTY;
        if !has_indices && parsed.attr_slices.len() == 1 {
            let (indices, _plan) = decode_idx_and_plan_fused(&parsed)?;
            let a = parsed.attr_slices.into_iter().next().unwrap();
            let prep = prepare_attr_decode_with_par(
                a.attr_codec,
                a.payload,
                a.comp_type,
                a.ncomp,
                vertex_count,
                true,
            )?;
            let raw = finish_attr_decode(prep, vertex_count, None, true)?;
            return Ok(PrimMesh {
                vertex_count,
                index_count,
                index_comp_type,
                mode,
                attrs: alloc::vec![AttrStream {
                    name: a.name,
                    comp_type: a.comp_type,
                    ncomp: a.ncomp,
                    normalized: a.normalized,
                    count: vertex_count,
                    bytes: raw,
                }],
                indices,
            });
        }

        // Stage 1 (barrier-free): unbroken `prepare_indices -> finish_indices_with_plan`
        // overlapped with per-attribute `prepare_attr` AND immediate finish of all
        // `PredPlanKind::None` attributes (e.g. Q16_DELTA, Q16_DELTA_DEC, INT_RAW, EMPTY).
        let idx_codec = parsed.idx_codec;
        let idx_payload = parsed.idx_payload;
        let plan_mode = parsed.plan_mode;
        let attr_slices = parsed.attr_slices;
        // When a large single primitive has few attributes (e.g. 3 attrs x 160k verts),
        // let multi-split Recoil rANS lanes work-steal across idle Rayon workers.
        let allow_attr_inner_par = attr_slices.len() <= 4 && vertex_count >= 65_536;

        let (idx_res, stage1_res) = rayon::join(
            || -> Result<(Vec<u8>, Option<crate::index_codec::PredPlan>), &'static str> {
                let prep_idx = prepare_indices_decode_with_par(
                    idx_codec,
                    idx_payload,
                    index_comp_type,
                    index_count,
                    false,
                )?;
                finish_indices_with_plan(prep_idx, vertex_count, plan_mode)
            },
            || {
                attr_slices
                    .into_par_iter()
                    .map(|a| {
                        let prep = prepare_attr_decode_with_par(
                            a.attr_codec,
                            a.payload,
                            a.comp_type,
                            a.ncomp,
                            vertex_count,
                            allow_attr_inner_par,
                        )?;
                        if a.plan_kind == PredPlanKind::None {
                            let raw = finish_attr_decode(prep, vertex_count, None, allow_attr_inner_par)?;
                            Ok(Stage1Attr::Done(AttrStream {
                                name: a.name,
                                comp_type: a.comp_type,
                                ncomp: a.ncomp,
                                normalized: a.normalized,
                                count: vertex_count,
                                bytes: raw,
                            }))
                        } else {
                            Ok(Stage1Attr::Pending {
                                name: a.name,
                                comp_type: a.comp_type,
                                ncomp: a.ncomp,
                                normalized: a.normalized,
                                prep,
                            })
                        }
                    })
                    .collect::<Result<Vec<Stage1Attr<'_>>, &'static str>>()
            },
        );
        let (indices, pred_plan) = idx_res?;
        let stage1 = stage1_res?;

        // Stage 2: Finish only remaining `PredPlan`-dependent attributes in parallel
        // (allowing inner palette gather parallelism when `<= 4` attributes share Stage 2).
        let mut slots: Vec<Option<AttrStream>> = Vec::with_capacity(stage1.len());
        let mut pending = Vec::new();
        for (idx, item) in stage1.into_iter().enumerate() {
            match item {
                Stage1Attr::Done(attr) => slots.push(Some(attr)),
                Stage1Attr::Pending {
                    name,
                    comp_type,
                    ncomp,
                    normalized,
                    prep,
                } => {
                    slots.push(None);
                    pending.push((idx, name, comp_type, ncomp, normalized, prep));
                }
            }
        }

        let plan_ref = pred_plan.as_ref();
        let allow_inner_par = pending.len() <= 4;
        if pending.len() == 1 {
            let (idx, name, comp_type, ncomp, normalized, prep) =
                pending.into_iter().next().unwrap();
            let raw = finish_attr_decode(prep, vertex_count, plan_ref, allow_inner_par)?;
            slots[idx] = Some(AttrStream {
                name,
                comp_type,
                ncomp,
                normalized,
                count: vertex_count,
                bytes: raw,
            });
        } else if !pending.is_empty() {
            let finished: Vec<(usize, AttrStream)> = pending
                .into_par_iter()
                .map(|(idx, name, comp_type, ncomp, normalized, prep)| {
                    let raw = finish_attr_decode(prep, vertex_count, plan_ref, allow_inner_par)?;
                    Ok((
                        idx,
                        AttrStream {
                            name,
                            comp_type,
                            ncomp,
                            normalized,
                            count: vertex_count,
                            bytes: raw,
                        },
                    ))
                })
                .collect::<Result<Vec<_>, &'static str>>()?;
            for (idx, attr) in finished {
                slots[idx] = Some(attr);
            }
        }

        let attrs: Vec<AttrStream> = slots.into_iter().map(Option::unwrap).collect();
        return Ok(PrimMesh {
            vertex_count,
            index_count,
            index_comp_type,
            mode,
            attrs,
            indices,
        });
    }

    let prep_idx = prepare_indices_decode_with_par(
        parsed.idx_codec,
        parsed.idx_payload,
        index_comp_type,
        index_count,
        allow_parallel,
    )?;
    let (indices, pred_plan) =
        finish_indices_with_plan(prep_idx, vertex_count, parsed.plan_mode)?;

    let mut attrs = Vec::with_capacity(parsed.attr_slices.len());
    for a in parsed.attr_slices {
        let p = if a.plan_kind != PredPlanKind::None {
            pred_plan.as_ref()
        } else {
            None
        };
        let raw = decode_attr_with_par(
            a.attr_codec,
            a.payload,
            a.comp_type,
            a.ncomp,
            vertex_count,
            p,
            allow_parallel,
        )?;
        attrs.push(AttrStream {
            name: a.name,
            comp_type: a.comp_type,
            ncomp: a.ncomp,
            normalized: a.normalized,
            count: vertex_count,
            bytes: raw,
        });
    }

    Ok(PrimMesh {
        vertex_count,
        index_count,
        index_comp_type,
        mode,
        attrs,
        indices,
    })
}

fn decode_quantized_prim(
    mesh_bytes: &[u8],
    i: &mut usize,
    allow_parallel: bool,
) -> Result<QuantizedPrim, &'static str> {
    let parsed = parse_prim_slices(mesh_bytes, i)?;
    let vertex_count = parsed.vertex_count;
    let index_count = parsed.index_count;
    let index_comp_type = parsed.index_comp_type;
    let mode = parsed.mode;

    #[cfg(feature = "parallel")]
    if allow_parallel && vertex_count >= 4096 {
        use rayon::prelude::*;

        let has_indices =
            index_count > 0 && parsed.idx_codec != crate::index_codec::IDX_EMPTY;
        if !has_indices && parsed.attr_slices.len() == 1 {
            let (indices, _plan) = decode_idx_and_plan_fused(&parsed)?;
            let a = parsed.attr_slices.into_iter().next().unwrap();
            let prep = prepare_attr_decode_with_par(
                a.attr_codec,
                a.payload,
                a.comp_type,
                a.ncomp,
                vertex_count,
                true,
            )?;
            let data = finish_attr_decode_quantized(prep, vertex_count, None)?;
            return Ok(QuantizedPrim {
                vertex_count,
                index_count,
                index_comp_type,
                mode,
                indices,
                attrs: alloc::vec![QuantizedAttr {
                    name: a.name,
                    comp_type: a.comp_type,
                    ncomp: a.ncomp,
                    normalized: a.normalized,
                    count: vertex_count,
                    data,
                }],
            });
        }

        // Stage 1 (barrier-free): unbroken `prepare_indices -> finish_indices_with_plan`
        // overlapped with per-attribute `prepare_attr` AND immediate finish of all
        // `PredPlanKind::None` attributes.
        let idx_codec = parsed.idx_codec;
        let idx_payload = parsed.idx_payload;
        let plan_mode = parsed.plan_mode;
        let attr_slices = parsed.attr_slices;
        let allow_attr_inner_par = attr_slices.len() <= 4 && vertex_count >= 65_536;

        let (idx_res, stage1_res) = rayon::join(
            || -> Result<(Vec<u8>, Option<crate::index_codec::PredPlan>), &'static str> {
                let prep_idx = prepare_indices_decode_with_par(
                    idx_codec,
                    idx_payload,
                    index_comp_type,
                    index_count,
                    false,
                )?;
                finish_indices_with_plan(prep_idx, vertex_count, plan_mode)
            },
            || {
                attr_slices
                    .into_par_iter()
                    .map(|a| {
                        let prep = prepare_attr_decode_with_par(
                            a.attr_codec,
                            a.payload,
                            a.comp_type,
                            a.ncomp,
                            vertex_count,
                            allow_attr_inner_par,
                        )?;
                        if a.plan_kind == PredPlanKind::None {
                            let data = finish_attr_decode_quantized(prep, vertex_count, None)?;
                            Ok(Stage1QuantAttr::Done(QuantizedAttr {
                                name: a.name,
                                comp_type: a.comp_type,
                                ncomp: a.ncomp,
                                normalized: a.normalized,
                                count: vertex_count,
                                data,
                            }))
                        } else {
                            Ok(Stage1QuantAttr::Pending {
                                name: a.name,
                                comp_type: a.comp_type,
                                ncomp: a.ncomp,
                                normalized: a.normalized,
                                prep,
                            })
                        }
                    })
                    .collect::<Result<Vec<Stage1QuantAttr<'_>>, &'static str>>()
            },
        );
        let (indices, pred_plan) = idx_res?;
        let stage1 = stage1_res?;

        // Stage 2: Remaining `PredPlan`-dependent attributes in parallel.
        let mut slots: Vec<Option<QuantizedAttr>> = Vec::with_capacity(stage1.len());
        let mut pending = Vec::new();
        for (idx, item) in stage1.into_iter().enumerate() {
            match item {
                Stage1QuantAttr::Done(attr) => slots.push(Some(attr)),
                Stage1QuantAttr::Pending {
                    name,
                    comp_type,
                    ncomp,
                    normalized,
                    prep,
                } => {
                    slots.push(None);
                    pending.push((idx, name, comp_type, ncomp, normalized, prep));
                }
            }
        }

        let plan_ref = pred_plan.as_ref();
        if pending.len() == 1 {
            let (idx, name, comp_type, ncomp, normalized, prep) =
                pending.into_iter().next().unwrap();
            let data = finish_attr_decode_quantized(prep, vertex_count, plan_ref)?;
            slots[idx] = Some(QuantizedAttr {
                name,
                comp_type,
                ncomp,
                normalized,
                count: vertex_count,
                data,
            });
        } else if !pending.is_empty() {
            let finished: Vec<(usize, QuantizedAttr)> = pending
                .into_par_iter()
                .map(|(idx, name, comp_type, ncomp, normalized, prep)| {
                    let data = finish_attr_decode_quantized(prep, vertex_count, plan_ref)?;
                    Ok((
                        idx,
                        QuantizedAttr {
                            name,
                            comp_type,
                            ncomp,
                            normalized,
                            count: vertex_count,
                            data,
                        },
                    ))
                })
                .collect::<Result<Vec<_>, &'static str>>()?;
            for (idx, attr) in finished {
                slots[idx] = Some(attr);
            }
        }

        let attrs: Vec<QuantizedAttr> = slots.into_iter().map(Option::unwrap).collect();
        return Ok(QuantizedPrim {
            vertex_count,
            index_count,
            index_comp_type,
            mode,
            indices,
            attrs,
        });
    }

    let prep_idx = prepare_indices_decode_with_par(
        parsed.idx_codec,
        parsed.idx_payload,
        index_comp_type,
        index_count,
        allow_parallel,
    )?;
    let (indices, pred_plan) =
        finish_indices_with_plan(prep_idx, vertex_count, parsed.plan_mode)?;

    let mut attrs = Vec::with_capacity(parsed.attr_slices.len());
    for a in parsed.attr_slices {
        let p = if a.plan_kind != PredPlanKind::None {
            pred_plan.as_ref()
        } else {
            None
        };
        let data = decode_attr_quantized_with_par(
            a.attr_codec,
            a.payload,
            a.comp_type,
            a.ncomp,
            vertex_count,
            p,
            allow_parallel,
        )?;
        attrs.push(QuantizedAttr {
            name: a.name,
            comp_type: a.comp_type,
            ncomp: a.ncomp,
            normalized: a.normalized,
            count: vertex_count,
            data,
        });
    }

    Ok(QuantizedPrim {
        vertex_count,
        index_count,
        index_comp_type,
        mode,
        indices,
        attrs,
    })
}

/// Per-phase decode timing breakdown for benchmarking and profiling (`feature = "std"`).
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct DecodePhaseStats {
    pub serial_idx_ms: f64,
    pub serial_plan_ms: f64,
    pub serial_entropy_ms: f64,
    pub serial_finish_ms: f64,
    pub par_stage1_ms: f64,
    pub par_finish_ms: f64,
    pub prim0_codecs: String,
}

#[cfg(feature = "std")]
fn idx_codec_label(c: u8) -> &'static str {
    match c {
        crate::index_codec::IDX_EMPTY => "EMPTY",
        crate::index_codec::IDX_FIFO_HWM => "FIFO_HWM",
        crate::index_codec::IDX_DELTA => "DELTA",
        crate::index_codec::IDX_MESHLET_STRIP => "MESHLET",
        _ => "UNKNOWN",
    }
}

#[cfg(feature = "std")]
fn attr_codec_label(c: u8) -> &'static str {
    match c {
        crate::attr_codec::ATTR_EMPTY => "EMPTY",
        crate::attr_codec::ATTR_QUANT16_PARALLELOGRAM => "Q16_PARA",
        crate::attr_codec::ATTR_QUANT16_DELTA => "Q16_DELTA",
        crate::attr_codec::ATTR_OCT_NORMAL => "OCT_NORM",
        crate::attr_codec::ATTR_INT_DELTA => "INT_DELTA",
        crate::attr_codec::ATTR_INT_RAW => "INT_RAW",
        crate::attr_codec::ATTR_QUANT16_PARA_DECORR => "Q16_PARA_DEC",
        crate::attr_codec::ATTR_QUANT16_DELTA_DECORR => "Q16_DELTA_DEC",
        crate::attr_codec::ATTR_QUANT16_PALETTE => "PALETTE",
        _ => "UNKNOWN",
    }
}

/// Measure one serial phase-breakdown pass (and parallel stage1/finish pass when
/// `feature = "parallel"` is enabled) over the Mesh Section of an `SMP4` stream.
#[cfg(feature = "std")]
pub fn decode_phase_stats(bytes: &[u8]) -> Result<DecodePhaseStats, &'static str> {
    use core::fmt::Write;
    use std::time::Instant;

    let hdr = read_header(bytes)?;
    if hdr.gpu_meshlets() {
        return Err("gpu meshlets");
    }
    let mesh_end = HEADER_LEN + hdr.mesh_len as usize;
    let mesh_bytes = &bytes[HEADER_LEN..mesh_end];
    let nprims = hdr.nprims as usize;
    if nprims > mesh_bytes.len() / 17 {
        return Err("nprims");
    }

    let mut parsed_prims = Vec::with_capacity(nprims);
    let mut i = 0usize;
    for _ in 0..nprims {
        parsed_prims.push(parse_prim_slices(mesh_bytes, &mut i)?);
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }

    let mut prim0_codecs = String::new();
    if let Some(p0) = parsed_prims.first() {
        let _ = write!(prim0_codecs, "idx={}", idx_codec_label(p0.idx_codec));
        for a in &p0.attr_slices {
            let _ = write!(prim0_codecs, " {}={}", a.name, attr_codec_label(a.attr_codec));
        }
    }

    // 1. Serial per-phase timing across all primitives.
    let mut serial_idx_ms = 0.0f64;
    let mut serial_plan_ms = 0.0f64;
    let mut serial_entropy_ms = 0.0f64;
    let mut serial_finish_ms = 0.0f64;

    for parsed in &parsed_prims {
        let t0 = Instant::now();
        let prep_idx = prepare_indices_decode_with_par(
            parsed.idx_codec,
            parsed.idx_payload,
            parsed.index_comp_type,
            parsed.index_count,
            false,
        )?;
        serial_idx_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let (indices, pred_plan) =
            finish_indices_with_plan(prep_idx, parsed.vertex_count, parsed.plan_mode)?;
        core::hint::black_box(indices.len());
        serial_plan_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let mut prepared: Vec<PreparedAttr<'_>> = Vec::with_capacity(parsed.attr_slices.len());
        for a in &parsed.attr_slices {
            prepared.push(prepare_attr_decode_with_par(
                a.attr_codec,
                a.payload,
                a.comp_type,
                a.ncomp,
                parsed.vertex_count,
                false,
            )?);
        }
        serial_entropy_ms += t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let plan_ref = pred_plan.as_ref();
        for (a, prep) in parsed.attr_slices.iter().zip(prepared) {
            let p = if a.plan_kind != PredPlanKind::None {
                plan_ref
            } else {
                None
            };
            let raw = finish_attr_decode(prep, parsed.vertex_count, p, false)?;
            core::hint::black_box(raw.len());
        }
        serial_finish_ms += t3.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Parallel barrier-free 2-stage timing (mirrors decode_prim for single-prim large meshes):
    // `par_stage1_ms` = (unbroken idx entropy + fused replay/plan) || (attr entropy + finish None attrs),
    // `par_finish_ms` = Stage 2 (PredPlan-dependent attributes).
    #[cfg(feature = "parallel")]
    let (par_stage1_ms, par_finish_ms) = if nprims == 1 && parsed_prims[0].vertex_count >= 4096 {
        use rayon::prelude::*;
        let parsed = &parsed_prims[0];
        let vc = parsed.vertex_count;
        let allow_attr_inner_par = parsed.attr_slices.len() <= 4 && vc >= 65_536;
        let t0 = Instant::now();
        let (idx_res, attr_res) = rayon::join(
            || decode_idx_and_plan_fused(parsed),
            || {
                parsed
                    .attr_slices
                    .par_iter()
                    .map(|a| -> Result<Option<PreparedAttr<'_>>, &'static str> {
                        let prep = prepare_attr_decode_with_par(
                            a.attr_codec,
                            a.payload,
                            a.comp_type,
                            a.ncomp,
                            vc,
                            allow_attr_inner_par,
                        )?;
                        if a.plan_kind == PredPlanKind::None {
                            core::hint::black_box(
                                finish_attr_decode(prep, vc, None, allow_attr_inner_par)?.len(),
                            );
                            Ok(None)
                        } else {
                            Ok(Some(prep))
                        }
                    })
                    .collect::<Result<Vec<_>, &'static str>>()
            },
        );
        let (indices, pred_plan) = idx_res?;
        core::hint::black_box(indices.len());
        let pending: Vec<PreparedAttr<'_>> = attr_res?.into_iter().flatten().collect();
        let s1 = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let plan_ref = pred_plan.as_ref();
        let allow_inner_par = pending.len() <= 4;
        if pending.len() == 1 {
            let prep = pending.into_iter().next().unwrap();
            core::hint::black_box(finish_attr_decode(prep, vc, plan_ref, allow_inner_par)?.len());
        } else if !pending.is_empty() {
            let _lens: Vec<usize> = pending
                .into_par_iter()
                .map(|prep| Ok(finish_attr_decode(prep, vc, plan_ref, allow_inner_par)?.len()))
                .collect::<Result<Vec<_>, &'static str>>()?;
            core::hint::black_box(_lens.len());
        }
        let s2 = t1.elapsed().as_secs_f64() * 1000.0;
        (s1, s2)
    } else {
        (serial_idx_ms + serial_plan_ms + serial_entropy_ms, serial_finish_ms)
    };

    #[cfg(not(feature = "parallel"))]
    let (par_stage1_ms, par_finish_ms) = (
        serial_idx_ms + serial_plan_ms + serial_entropy_ms,
        serial_finish_ms,
    );

    Ok(DecodePhaseStats {
        serial_idx_ms,
        serial_plan_ms,
        serial_entropy_ms,
        serial_finish_ms,
        par_stage1_ms,
        par_finish_ms,
        prim0_codecs,
    })
}

fn preflight_prim_budget(mesh_bytes: &[u8], i: &mut usize) -> Result<usize, &'static str> {
    let parsed = parse_prim_slices(mesh_bytes, i)?;
    let vc = parsed.vertex_count as usize;
    let ic = parsed.index_count as usize;
    let mut bytes = 0usize;

    if ic > 0 {
        let idx_elem = match parsed.index_comp_type {
            5121 => 1usize,
            5123 => 2usize,
            5125 => 4usize,
            _ => return Err("idx comp_type"),
        };
        let idx_bytes = ic.checked_mul(idx_elem).ok_or("decode budget")?;
        bytes = bytes.checked_add(idx_bytes).ok_or("decode budget")?;
    }

    if parsed.plan_mode != IndexPlanMode::None && vc > 0 {
        // Account for `PredPlan` (`16 B/vert` + `1 B/vert` seen) plus temporary `Vec<u32>` indices.
        let plan_bytes = vc.checked_mul(17).ok_or("decode budget")?;
        let tmp_idx_bytes = ic.checked_mul(4).ok_or("decode budget")?;
        bytes = bytes
            .checked_add(plan_bytes)
            .and_then(|v| v.checked_add(tmp_idx_bytes))
            .ok_or("decode budget")?;
    }

    for a in &parsed.attr_slices {
        if a.ncomp == 0 || a.ncomp > 4 {
            return Err("ncomp");
        }
        let csize = comp_type_size(a.comp_type)?;
        let attr_bytes = vc
            .checked_mul(a.ncomp as usize)
            .and_then(|v| v.checked_mul(csize))
            .ok_or("decode budget")?;
        bytes = bytes.checked_add(attr_bytes).ok_or("decode budget")?;
    }

    Ok(bytes)
}

fn preflight_mesh_budget(
    mesh_bytes: &[u8],
    nprims: usize,
    max_bytes: usize,
) -> Result<usize, &'static str> {
    if nprims > mesh_bytes.len() / 17 {
        return Err("nprims");
    }
    let mut i = 0usize;
    let mut total = 0usize;
    for _ in 0..nprims {
        let p_bytes = preflight_prim_budget(mesh_bytes, &mut i)?;
        total = total.checked_add(p_bytes).ok_or("decode budget")?;
        if total > max_bytes {
            return Err("decode budget");
        }
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(total)
}

fn decode_mesh_section(mesh_bytes: &[u8], nprims: usize) -> Result<Vec<PrimMesh>, &'static str> {
    let _ = preflight_mesh_budget(mesh_bytes, nprims, MAX_DECODE_BYTES)?;

    #[cfg(feature = "parallel")]
    if nprims > 1 {
        use rayon::prelude::*;
        let mut i = 0usize;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(nprims).map_err(|_| "oom")?;
        for _ in 0..nprims {
            let start = i;
            skip_prim(mesh_bytes, &mut i)?;
            ranges.push((start, i));
        }
        if i != mesh_bytes.len() {
            return Err("mesh trailing");
        }
        return ranges
            .into_par_iter()
            .map(|(start, end)| {
                let mut pos = 0usize;
                let prim = decode_prim(&mesh_bytes[start..end], &mut pos, false)?;
                if pos != end - start {
                    return Err("mesh trailing");
                }
                Ok(prim)
            })
            .collect();
    }

    let mut i = 0usize;
    let mut prims = Vec::new();
    prims.try_reserve_exact(nprims).map_err(|_| "oom")?;
    for _ in 0..nprims {
        prims.push(decode_prim(mesh_bytes, &mut i, nprims == 1)?);
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(prims)
}

fn decode_quantized_mesh_section(
    mesh_bytes: &[u8],
    nprims: usize,
) -> Result<Vec<QuantizedPrim>, &'static str> {
    let _ = preflight_mesh_budget(mesh_bytes, nprims, MAX_DECODE_BYTES)?;

    #[cfg(feature = "parallel")]
    if nprims > 1 {
        use rayon::prelude::*;
        let mut i = 0usize;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(nprims).map_err(|_| "oom")?;
        for _ in 0..nprims {
            let start = i;
            skip_prim(mesh_bytes, &mut i)?;
            ranges.push((start, i));
        }
        if i != mesh_bytes.len() {
            return Err("mesh trailing");
        }
        return ranges
            .into_par_iter()
            .map(|(start, end)| {
                let mut pos = 0usize;
                let prim = decode_quantized_prim(&mesh_bytes[start..end], &mut pos, false)?;
                if pos != end - start {
                    return Err("mesh trailing");
                }
                Ok(prim)
            })
            .collect();
    }

    let mut i = 0usize;
    let mut prims = Vec::new();
    prims.try_reserve_exact(nprims).map_err(|_| "oom")?;
    for _ in 0..nprims {
        prims.push(decode_quantized_prim(mesh_bytes, &mut i, nprims == 1)?);
    }
    if i != mesh_bytes.len() {
        return Err("mesh trailing");
    }
    Ok(prims)
}

const SCENE_CODEC_RAW: u8 = 0;
const SCENE_CODEC_RECOIL: u8 = 1;
const SCENE_CODEC_LZ_RECOIL: u8 = 2;

const LZ_HASH_BITS: usize = 14;
const LZ_HASH_SIZE: usize = 1 << LZ_HASH_BITS;
const LZ_MIN_MATCH: usize = 4;
const LZ_MAX_DIST: usize = 65_535;
const LZ_MAX_MATCH: usize = 16_384;

#[inline]
fn lz_hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - LZ_HASH_BITS)) as usize
}

fn push_varint(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

fn read_varint(src: &[u8], pos: &mut usize) -> Result<usize, &'static str> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= src.len() {
            return Err("lz varint eof");
        }
        let b = src[*pos];
        *pos += 1;
        if shift >= 28 {
            return Err("lz varint overflow");
        }
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn write_lz_substream(out: &mut Vec<u8>, raw: &[u8], recoil: RecoilConfig) -> Result<(), &'static str> {
    if raw.len() >= 64 {
        let comp = encode_rans_recoil(raw, recoil);
        if comp.len() < raw.len() {
            out.push(1);
            write_u32_le(out, u32::try_from(comp.len()).map_err(|_| "lz sub len")?);
            out.extend_from_slice(&comp);
            return Ok(());
        }
    }
    out.push(0);
    write_u32_le(out, u32::try_from(raw.len()).map_err(|_| "lz sub len")?);
    out.extend_from_slice(raw);
    Ok(())
}

fn read_lz_substream(
    src: &[u8],
    i: &mut usize,
    raw_len: usize,
) -> Result<Vec<u8>, &'static str> {
    if *i >= src.len() {
        return Err("lz sub hdr");
    }
    let sub_codec = src[*i];
    *i += 1;
    let comp_len = read_u32_le(src, i)? as usize;
    let end = i.checked_add(comp_len).ok_or("lz sub len")?;
    if end > src.len() {
        return Err("lz sub len");
    }
    let slice = &src[*i..end];
    *i = end;
    match sub_codec {
        0 => {
            if slice.len() != raw_len {
                return Err("lz sub raw len");
            }
            Ok(slice.to_vec())
        }
        1 => decode_rans_recoil(slice, raw_len),
        _ => Err("lz sub codec"),
    }
}

#[inline]
fn find_best_match(
    raw: &[u8],
    pos: usize,
    slot: [u32; 2],
) -> (usize, usize) {
    let mut best_len = 0usize;
    let mut best_dist = 0usize;
    let max_len = (raw.len() - pos).min(LZ_MAX_MATCH);
    if max_len < LZ_MIN_MATCH {
        return (0, 0);
    }
    for &cand_u32 in &slot {
        if cand_u32 == u32::MAX {
            continue;
        }
        let cand = cand_u32 as usize;
        if cand >= pos {
            continue;
        }
        let dist = pos - cand;
        if dist == 0 || dist > LZ_MAX_DIST {
            continue;
        }
        if raw[cand..cand + LZ_MIN_MATCH] != raw[pos..pos + LZ_MIN_MATCH] {
            continue;
        }
        let mut mlen = LZ_MIN_MATCH;
        while mlen < max_len && raw[cand + mlen] == raw[pos + mlen] {
            mlen += 1;
        }
        if mlen > best_len || (mlen == best_len && dist < best_dist) {
            best_len = mlen;
            best_dist = dist;
        }
    }
    (best_len, best_dist)
}

#[inline]
fn insert_hash(table: &mut [[u32; 2]], raw: &[u8], pos: usize) {
    if pos + LZ_MIN_MATCH <= raw.len() {
        let h = lz_hash4(raw, pos);
        let prev = table[h][0];
        table[h] = [pos as u32, prev];
    }
}

fn encode_scene_lz_recoil(raw: &[u8], recoil: RecoilConfig) -> Result<Vec<u8>, &'static str> {
    let n = raw.len();
    let mut table = alloc::vec![[u32::MAX; 2]; LZ_HASH_SIZE];
    let mut tokens = Vec::with_capacity(n / 8 + 16);
    let mut literals = Vec::with_capacity(n / 2 + 16);
    let mut dist_lo = Vec::with_capacity(n / 8 + 16);
    let mut dist_hi = Vec::with_capacity(n / 8 + 16);
    let mut extra = Vec::new();

    let mut pos = 0usize;
    let mut anchor = 0usize;

    while pos + LZ_MIN_MATCH <= n {
        let h = lz_hash4(raw, pos);
        let slot = table[h];
        table[h] = [pos as u32, slot[0]];

        let (mut mlen, mut mdist) = find_best_match(raw, pos, slot);
        if mlen >= LZ_MIN_MATCH {
            // One-step lazy match: if pos+1 yields a strictly better match, emit raw[pos] as literal.
            if pos + 1 + LZ_MIN_MATCH <= n && mlen < LZ_MAX_MATCH {
                let h_next = lz_hash4(raw, pos + 1);
                let (next_len, next_dist) = find_best_match(raw, pos + 1, table[h_next]);
                if next_len > mlen + 1 {
                    pos += 1;
                    let slot2 = table[h_next];
                    table[h_next] = [pos as u32, slot2[0]];
                    mlen = next_len;
                    mdist = next_dist;
                }
            }

            let lit_len = pos - anchor;
            let lit_code = lit_len.min(15) as u8;
            let m_adj = mlen - LZ_MIN_MATCH; // >= 0
            let match_code = (m_adj + 1).min(15) as u8; // 1..=15
            tokens.push((lit_code << 4) | match_code);
            if lit_len >= 15 {
                push_varint(&mut extra, lit_len - 15);
            }
            if m_adj >= 14 {
                push_varint(&mut extra, m_adj - 14);
            }
            literals.extend_from_slice(&raw[anchor..pos]);
            let d = (mdist - 1) as u16;
            dist_lo.push((d & 0xFF) as u8);
            dist_hi.push((d >> 8) as u8);

            // Insert intermediate positions for strong match chaining without excessive work.
            let step_end = (pos + mlen).min(n);
            let mut k = pos + 1;
            let stride = if mlen > 64 { 4 } else { 1 };
            while k < step_end {
                insert_hash(&mut table, raw, k);
                k += stride;
            }
            pos += mlen;
            anchor = pos;
        } else {
            pos += 1;
        }
    }

    // Trailing literals (match_code = 0).
    let tail_len = n - anchor;
    if tail_len > 0 {
        let lit_code = tail_len.min(15) as u8;
        tokens.push(lit_code << 4);
        if tail_len >= 15 {
            push_varint(&mut extra, tail_len - 15);
        }
        literals.extend_from_slice(&raw[anchor..n]);
    }

    let mut out = Vec::with_capacity(16 + tokens.len() + literals.len() / 2);
    write_u32_le(&mut out, u32::try_from(tokens.len()).map_err(|_| "lz len")?);
    write_u32_le(&mut out, u32::try_from(literals.len()).map_err(|_| "lz len")?);
    write_u32_le(&mut out, u32::try_from(dist_lo.len()).map_err(|_| "lz len")?);
    write_u32_le(&mut out, u32::try_from(extra.len()).map_err(|_| "lz len")?);
    write_lz_substream(&mut out, &tokens, recoil)?;
    write_lz_substream(&mut out, &literals, recoil)?;
    write_lz_substream(&mut out, &dist_lo, recoil)?;
    write_lz_substream(&mut out, &dist_hi, recoil)?;
    write_lz_substream(&mut out, &extra, recoil)?;
    Ok(out)
}

fn decode_scene_lz_recoil(comp: &[u8], raw_len: usize) -> Result<Vec<u8>, &'static str> {
    if raw_len > MAX_SCENE_BYTES {
        return Err("scene overflow");
    }
    let mut i = 0usize;
    let n_tokens = read_u32_le(comp, &mut i)? as usize;
    let n_literals = read_u32_le(comp, &mut i)? as usize;
    let n_matches = read_u32_le(comp, &mut i)? as usize;
    let extra_len = read_u32_le(comp, &mut i)? as usize;

    // Strict pre-decode bounds against raw_len to prevent allocation bombs.
    if n_tokens > raw_len || n_literals > raw_len || n_matches > raw_len / LZ_MIN_MATCH || extra_len > raw_len {
        return Err("lz bounds");
    }

    let tokens = read_lz_substream(comp, &mut i, n_tokens)?;
    let literals = read_lz_substream(comp, &mut i, n_literals)?;
    let dist_lo = read_lz_substream(comp, &mut i, n_matches)?;
    let dist_hi = read_lz_substream(comp, &mut i, n_matches)?;
    let extra = read_lz_substream(comp, &mut i, extra_len)?;
    if i != comp.len() {
        return Err("lz trailing");
    }

    let mut out = Vec::with_capacity(raw_len.min(comp.len().saturating_mul(16).max(1024)));
    let mut lit_pos = 0usize;
    let mut match_idx = 0usize;
    let mut extra_pos = 0usize;

    for &tok in &tokens {
        let lit_code = (tok >> 4) as usize;
        let match_code = (tok & 0x0F) as usize;

        let lit_len = if lit_code == 15 {
            15usize
                .checked_add(read_varint(&extra, &mut extra_pos)?)
                .ok_or("lz lit overflow")?
        } else {
            lit_code
        };
        let match_len = if match_code == 0 {
            0usize
        } else if match_code == 15 {
            (LZ_MIN_MATCH + 14)
                .checked_add(read_varint(&extra, &mut extra_pos)?)
                .ok_or("lz match overflow")?
        } else {
            match_code + (LZ_MIN_MATCH - 1)
        };

        if lit_len > 0 {
            let lit_end = lit_pos.checked_add(lit_len).ok_or("lz lit oob")?;
            if lit_end > literals.len() {
                return Err("lz lit oob");
            }
            let out_end = out.len().checked_add(lit_len).ok_or("lz out overflow")?;
            if out_end > raw_len {
                return Err("lz out overflow");
            }
            out.extend_from_slice(&literals[lit_pos..lit_end]);
            lit_pos = lit_end;
        }

        if match_len > 0 {
            if match_idx >= n_matches {
                return Err("lz match count");
            }
            let dist = (usize::from(dist_lo[match_idx]) | (usize::from(dist_hi[match_idx]) << 8)) + 1;
            match_idx += 1;
            if dist > out.len() {
                return Err("lz match dist");
            }
            let out_end = out.len().checked_add(match_len).ok_or("lz out overflow")?;
            if out_end > raw_len {
                return Err("lz out overflow");
            }
            let src_start = out.len() - dist;
            if dist >= match_len {
                out.extend_from_within(src_start..src_start + match_len);
            } else {
                for k in 0..match_len {
                    let b = out[src_start + k];
                    out.push(b);
                }
            }
        }
    }

    if lit_pos != literals.len()
        || match_idx != n_matches
        || extra_pos != extra.len()
        || out.len() != raw_len
    {
        return Err("lz size mismatch");
    }
    Ok(out)
}

fn compress_optional_recoil(raw: &[u8], allow_compress: bool, recoil: RecoilConfig) -> (u8, Vec<u8>) {
    if !allow_compress || raw.len() < 64 {
        return (SCENE_CODEC_RAW, raw.to_vec());
    }
    let mut best_codec = SCENE_CODEC_RAW;
    let mut best_bytes = raw.to_vec();

    let rans_comp = encode_rans_recoil(raw, recoil);
    if rans_comp.len() < best_bytes.len() {
        best_codec = SCENE_CODEC_RECOIL;
        best_bytes = rans_comp;
    }
    if let Ok(lz_comp) = encode_scene_lz_recoil(raw, recoil) {
        if lz_comp.len() < best_bytes.len() {
            best_codec = SCENE_CODEC_LZ_RECOIL;
            best_bytes = lz_comp;
        }
    }
    (best_codec, best_bytes)
}

fn decompress_optional_recoil(
    codec: u8,
    comp: &[u8],
    raw_len: usize,
    allow_compressed: bool,
) -> Result<Vec<u8>, &'static str> {
    if raw_len > MAX_SCENE_BYTES {
        return Err("scene overflow");
    }
    match codec {
        SCENE_CODEC_RAW => {
            if comp.len() != raw_len {
                return Err("scene raw len");
            }
            Ok(comp.to_vec())
        }
        SCENE_CODEC_RECOIL => {
            if !allow_compressed {
                return Err("scene codec");
            }
            decode_rans_recoil(comp, raw_len)
        }
        SCENE_CODEC_LZ_RECOIL => {
            if !allow_compressed {
                return Err("scene codec");
            }
            decode_scene_lz_recoil(comp, raw_len)
        }
        _ => Err("scene codec"),
    }
}

fn encode_scene_section(
    scene: &SceneSkeleton,
    prims: &[PrimMesh],
    compress_scene: bool,
    recoil: RecoilConfig,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if scene.bindings.len() != prims.len() {
        return Err("scene bindings");
    }
    if scene.template_json.len() > MAX_SCENE_BYTES || scene.other_bin.len() > MAX_SCENE_BYTES {
        return Err("scene overflow");
    }
    let json_raw_len = u32::try_from(scene.template_json.len()).map_err(|_| "scene json len")?;
    let (json_codec, json_comp) =
        compress_optional_recoil(&scene.template_json, compress_scene, recoil);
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
    let (other_codec, other_comp) =
        compress_optional_recoil(&scene.other_bin, compress_scene, recoil);
    out.push(other_codec);
    write_u32_le(out, other_raw_len);
    write_u32_le(
        out,
        u32::try_from(other_comp.len()).map_err(|_| "other bin len")?,
    );
    out.extend_from_slice(&other_comp);

    // Pre-compressed image buffers (PNG, JPEG, WebP, KTX2) are stored verbatim.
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
    allow_compressed: bool,
    remaining_budget: usize,
) -> Result<SceneSkeleton, &'static str> {
    let mut i = 0usize;
    let json_raw_len = read_u32_le(scene_bytes, &mut i)? as usize;
    if json_raw_len > remaining_budget {
        return Err("decode budget");
    }
    let mut budget = remaining_budget - json_raw_len;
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
    let template_json = decompress_optional_recoil(
        json_codec,
        &scene_bytes[i..json_end],
        json_raw_len,
        allow_compressed,
    )?;
    i = json_end;

    let mut bindings = Vec::new();
    bindings.try_reserve_exact(prims.len()).map_err(|_| "oom")?;
    for prim in prims {
        let idx_acc = read_u32_le(scene_bytes, &mut i)?;
        let mut attr_accs = Vec::new();
        attr_accs
            .try_reserve_exact(prim.attrs.len())
            .map_err(|_| "oom")?;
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
    if other_raw_len > budget {
        return Err("decode budget");
    }
    budget -= other_raw_len;
    let other_comp_len = read_u32_le(scene_bytes, &mut i)? as usize;
    let other_end = i.checked_add(other_comp_len).ok_or("scene other")?;
    if other_end > scene_bytes.len() {
        return Err("scene other");
    }
    let other_bin = decompress_optional_recoil(
        other_codec,
        &scene_bytes[i..other_end],
        other_raw_len,
        allow_compressed,
    )?;
    i = other_end;

    let image_len = read_u32_le(scene_bytes, &mut i)? as usize;
    if image_len > budget {
        return Err("decode budget");
    }
    let image_end = i.checked_add(image_len).ok_or("scene image")?;
    if image_end != scene_bytes.len() {
        return Err("scene trailing");
    }
    let mut image_bin = Vec::new();
    image_bin.try_reserve_exact(image_len).map_err(|_| "oom")?;
    image_bin.extend_from_slice(&scene_bytes[i..image_end]);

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
            if a.mode == 4
                && b.mode == 4
                && a.index_count == b.index_count
                && a.index_comp_type == b.index_comp_type
                && a.index_comp_type != 0
            {
                let ua = u32s_from_indices(&a.indices, a.index_comp_type)?;
                let ub = u32s_from_indices(&b.indices, b.index_comp_type)?;
                if !triangles_winding_equal(&ua, &ub) {
                    err.indices_ok = false;
                }
            } else {
                err.indices_ok = false;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    fn make_synthetic_gltf_json(num_nodes: usize) -> Vec<u8> {
        let mut s = String::from(r#"{"asset":{"version":"2.0","generator":"test"},"scene":0,"scenes":[{"nodes":["#);
        for i in 0..num_nodes {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{i}"));
        }
        s.push_str(r#"]}],"nodes":["#);
        for i in 0..num_nodes {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                r#"{{"name":"structural_part_{i:04}","mesh":{i},"translation":[{:.3},{:.3},0.0],"rotation":[0,0,0,1]}}"#,
                (i % 16) as f32 * 1.25,
                (i / 16) as f32 * 2.5
            ));
        }
        s.push_str(r#"],"accessors":["#);
        for i in 0..num_nodes {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                r#"{{"bufferView":{},"componentType":5126,"count":128,"type":"VEC3","min":[0,0,0],"max":[1,1,1]}}"#,
                i * 2
            ));
        }
        s.push_str(r#"]}"#);
        s.into_bytes()
    }

    #[test]
    fn scene_lz_recoil_roundtrip_and_beats_order0_rans() {
        let json = make_synthetic_gltf_json(300);
        assert!(json.len() > 50_000);
        let rans_only = encode_rans_recoil(&json, RecoilConfig::auto());
        let (codec, comp) = compress_optional_recoil(&json, true, RecoilConfig::auto());
        assert_eq!(codec, SCENE_CODEC_LZ_RECOIL);
        assert!(
            comp.len() * 5 < json.len(),
            "expected >5x compression on repetitive glTF JSON, got {} -> {}",
            json.len(),
            comp.len()
        );
        assert!(
            comp.len() * 2 < rans_only.len(),
            "expected LZ+Recoil ({}) to strongly beat order-0 rANS ({})",
            comp.len(),
            rans_only.len()
        );
        let decoded = decompress_optional_recoil(codec, &comp, json.len(), true).expect("decode lz");
        assert_eq!(decoded, json);

        // Exercise RLE overlap (dist=1, dist=3), long literal runs (>300), long matches (>300), and tail literals.
        let mut tricky = Vec::new();
        for i in 0..400u16 {
            tricky.push(((i.wrapping_mul(37)) ^ (i >> 3)) as u8);
        }
        tricky.extend(core::iter::repeat_n(b'A', 600)); // dist=1 RLE match > 300
        for _ in 0..200 {
            tricky.extend_from_slice(b"xyz"); // dist=3 overlap match
        }
        tricky.extend_from_slice(b"tail-literals-end!");
        let lz = encode_scene_lz_recoil(&tricky, RecoilConfig::auto()).expect("encode tricky");
        let dec = decode_scene_lz_recoil(&lz, tricky.len()).expect("decode tricky");
        assert_eq!(dec, tricky);
    }

    #[test]
    fn scene_lz_recoil_rejects_adversarial_payloads() {
        // Helper to pack raw (uncompressed sub-streams) LZ payload for targeted corruption tests.
        fn build_raw_lz(
            tokens: &[u8],
            literals: &[u8],
            dist_lo: &[u8],
            dist_hi: &[u8],
            extra: &[u8],
        ) -> Vec<u8> {
            let mut out = Vec::new();
            write_u32_le(&mut out, tokens.len() as u32);
            write_u32_le(&mut out, literals.len() as u32);
            write_u32_le(&mut out, dist_lo.len() as u32);
            write_u32_le(&mut out, extra.len() as u32);
            for s in [tokens, literals, dist_lo, dist_hi, extra] {
                out.push(0); // raw sub-stream
                write_u32_le(&mut out, s.len() as u32);
                out.extend_from_slice(s);
            }
            out
        }

        // 1) Out-of-bounds match distance (dist=5 when only 2 bytes emitted).
        let bad_dist = build_raw_lz(&[(2 << 4) | 1], b"ab", &[4], &[0], &[]);
        assert_eq!(decode_scene_lz_recoil(&bad_dist, 6).unwrap_err(), "lz match dist");

        // 2) Expansion bomb: match claims 200 bytes when raw_len is only 16.
        let mut bomb_extra = Vec::new();
        push_varint(&mut bomb_extra, 200);
        let bomb = build_raw_lz(&[(4 << 4) | 15], b"abcd", &[0], &[0], &bomb_extra);
        assert_eq!(decode_scene_lz_recoil(&bomb, 16).unwrap_err(), "lz out overflow");

        // 3) Count bomb: n_tokens > raw_len rejected before decoding substreams.
        let mut count_bomb = Vec::new();
        write_u32_le(&mut count_bomb, 1000);
        write_u32_le(&mut count_bomb, 0);
        write_u32_le(&mut count_bomb, 0);
        write_u32_le(&mut count_bomb, 0);
        assert_eq!(decode_scene_lz_recoil(&count_bomb, 16).unwrap_err(), "lz bounds");

        // 4) Varint overflow (unterminated continuation bytes).
        let bad_varint = build_raw_lz(&[(15 << 4)], &[b'x'; 20], &[], &[], &[0x80; 6]);
        assert_eq!(
            decode_scene_lz_recoil(&bad_varint, 100).unwrap_err(),
            "lz varint overflow"
        );

        // 5) Trailing garbage bytes after LZ payload.
        let mut trailing = build_raw_lz(&[(4 << 4)], b"abcd", &[], &[], &[]);
        trailing.push(0xFF);
        assert_eq!(decode_scene_lz_recoil(&trailing, 4).unwrap_err(), "lz trailing");

        // 6) Reject LZ codec when FLAG_SCENE_JSON_COMPRESSED is cleared.
        let valid_lz = build_raw_lz(&[(4 << 4)], b"abcd", &[], &[], &[]);
        assert_eq!(
            decompress_optional_recoil(SCENE_CODEC_LZ_RECOIL, &valid_lz, 4, false).unwrap_err(),
            "scene codec"
        );
    }

    #[test]
    fn large_single_prim_parallel_phase_split_roundtrip() {
        // 66x66 grid = 4356 vertices (>= 4096 parallel phase-split threshold).
        let side = 66usize;
        let vcount = (side * side) as u32;
        let mut pos = Vec::with_capacity((vcount as usize) * 12);
        let mut norm = Vec::with_capacity((vcount as usize) * 12);
        let mut uv = Vec::with_capacity((vcount as usize) * 8);
        let mut color = Vec::with_capacity((vcount as usize) * 16);
        let mut joints = Vec::with_capacity((vcount as usize) * 4);
        let mut weights = Vec::with_capacity((vcount as usize) * 8);
        let palette = [
            [0.2f32, 0.4, 0.8, 1.0],
            [0.9, 0.3, 0.1, 1.0],
            [0.1, 0.8, 0.2, 1.0],
            [0.7, 0.7, 0.7, 1.0],
        ];
        for r in 0..side {
            let y = r as f32 / (side - 1) as f32;
            for c in 0..side {
                let x = c as f32 / (side - 1) as f32;
                let z = (x * 6.0).sin() * (y * 6.0).cos() * 0.25;
                for v in [x * 10.0, y * 10.0, z] {
                    pos.extend_from_slice(&v.to_le_bytes());
                }
                let nx = -(x * 6.0).cos() * (y * 6.0).cos() * 0.15;
                let ny = (x * 6.0).sin() * (y * 6.0).sin() * 0.15;
                let nz = 1.0f32;
                let inv = 1.0 / libm_sqrt(nx * nx + ny * ny + nz * nz);
                for v in [nx * inv, ny * inv, nz * inv] {
                    norm.extend_from_slice(&v.to_le_bytes());
                }
                for v in [x, y] {
                    uv.extend_from_slice(&v.to_le_bytes());
                }
                let pal = palette[((r / 8) + (c / 8)) & 3];
                for v in pal {
                    color.extend_from_slice(&v.to_le_bytes());
                }
                joints.extend_from_slice(&[
                    (r & 7) as u8,
                    ((r + 1) & 7) as u8,
                    (c & 7) as u8,
                    0u8,
                ]);
                for w in [40000u16, 20000, 5535, 0] {
                    weights.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 6 * 2);
        for r in 0..(side - 1) {
            for c in 0..(side - 1) {
                let a = (r * side + c) as u16;
                let b = a + 1;
                let d = a + side as u16;
                let e = d + 1;
                for idx in [a, b, d, b, e, d] {
                    indices.extend_from_slice(&idx.to_le_bytes());
                }
            }
        }
        let mesh = GlbMesh {
            file_bytes: 0,
            json_bytes: 0,
            bin_bytes: 0,
            image_bytes: 0,
            mesh_bytes: 0,
            other_view_bytes: 0,
            scene_stats: Default::default(),
            prims: alloc::vec![PrimMesh {
                vertex_count: vcount,
                index_count: ((side - 1) * (side - 1) * 6) as u32,
                index_comp_type: 5123,
                mode: 4,
                attrs: alloc::vec![
                    AttrStream {
                        name: String::from("POSITION"),
                        comp_type: 5126,
                        ncomp: 3,
                        normalized: false,
                        count: vcount,
                        bytes: pos,
                    },
                    AttrStream {
                        name: String::from("NORMAL"),
                        comp_type: 5126,
                        ncomp: 3,
                        normalized: false,
                        count: vcount,
                        bytes: norm,
                    },
                    AttrStream {
                        name: String::from("TEXCOORD_0"),
                        comp_type: 5126,
                        ncomp: 2,
                        normalized: false,
                        count: vcount,
                        bytes: uv,
                    },
                    AttrStream {
                        name: String::from("COLOR_0"),
                        comp_type: 5126,
                        ncomp: 4,
                        normalized: false,
                        count: vcount,
                        bytes: color,
                    },
                    AttrStream {
                        name: String::from("JOINTS_0"),
                        comp_type: 5121,
                        ncomp: 4,
                        normalized: false,
                        count: vcount,
                        bytes: joints,
                    },
                    AttrStream {
                        name: String::from("WEIGHTS_0"),
                        comp_type: 5123,
                        ncomp: 4,
                        normalized: true,
                        count: vcount,
                        bytes: weights,
                    },
                ],
                indices,
            }],
            scene: None,
        };

        let smp = encode(&mesh).expect("encode large single prim");
        let dec = decode(&smp).expect("decode large single prim");
        let err = compare_quant(&mesh, &dec).expect("compare large single prim");
        assert!(err.counts_ok && err.indices_ok && err.int_attrs_ok);
        assert!(err.max_pos_m < 2e-4, "max_pos_m={}", err.max_pos_m);
        assert!(err.max_normal_deg < 0.25, "max_normal_deg={}", err.max_normal_deg);
    }

    fn reference_unpack_quantized_attr(attr: &QuantizedAttr) -> Vec<u8> {
        let count = attr.count as usize;
        let ncomp = attr.ncomp as usize;
        match &attr.data {
            QuantizedAttrData::Quant16Soa {
                channels,
                mins,
                scales,
                qmask,
                decorr,
            } => {
                assert_eq!(channels.len(), ncomp);
                for ch in channels {
                    assert_eq!(ch.len(), count);
                }
                let mut out = Vec::with_capacity(count * ncomp * 4);
                for v in 0..count {
                    let q0 = channels[0][v];
                    for c in 0..ncomp {
                        let q = if *decorr && (c == 1 || c == 2) {
                            channels[c][v].wrapping_add(q0) & *qmask
                        } else {
                            channels[c][v]
                        };
                        let val = mins[c] + (q as f32) * scales[c];
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
                out
            }
            QuantizedAttrData::OctNormal { qx, qy, inv_m } => {
                assert_eq!(qx.len(), count);
                assert_eq!(qy.len(), count);
                let mut out = Vec::with_capacity(count * 12);
                for (&xq, &yq) in qx.iter().zip(qy.iter()) {
                    let (x, y, z) =
                        crate::attr_codec::oct_decode_unit_one(i32::from(xq), i32::from(yq), *inv_m);
                    out.extend_from_slice(&x.to_le_bytes());
                    out.extend_from_slice(&y.to_le_bytes());
                    out.extend_from_slice(&z.to_le_bytes());
                }
                out
            }
            QuantizedAttrData::PaletteF32 { ids, palette } => {
                assert_eq!(ids.len(), count);
                assert_eq!(palette.len() % ncomp, 0);
                let mut out = Vec::with_capacity(count * ncomp * 4);
                for &id in ids {
                    let base = usize::from(id) * ncomp;
                    for c in 0..ncomp {
                        out.extend_from_slice(&palette[base + c].to_le_bytes());
                    }
                }
                out
            }
            QuantizedAttrData::RawBytes(bytes) => bytes.clone(),
        }
    }

    #[test]
    fn decode_quantized_matches_decode_across_all_attr_variants() {
        // Build a 2-primitive mesh exercising every QuantizedAttrData variant:
        // - Prim 0 (indexed, 512 verts):
        //   - POSITION (Quant16Soa, decorr=false, pos_bits=14)
        //   - NORMAL (OctNormal, oct8)
        //   - TEXCOORD_0 (Quant16Soa, decorr=false, 2-comp)
        //   - COLOR_0 (PaletteF32, discrete 8-color palette)
        //   - COLOR_1 (Quant16Soa, decorr=true, correlated grayscale RGB+A)
        //   - JOINTS_0 (RawBytes, u8x4)
        //   - WEIGHTS_0 (RawBytes, u16x4 normalized)
        // - Prim 1 (unindexed, 512 verts): delta-only paths for Quant16Soa (with/without decorr),
        //   OctNormal (OCT_PRED_DELTA), PaletteF32 (sequential FIFO), and RawBytes.
        let side_x = 32usize;
        let side_y = 16usize;
        let vcount = (side_x * side_y) as u32;
        let pal_colors: [[f32; 4]; 8] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [0.8, 0.4, 0.2, 1.0],
            [0.2, 0.6, 0.9, 1.0],
        ];
        let mut pos = Vec::with_capacity(vcount as usize * 12);
        let mut norm = Vec::with_capacity(vcount as usize * 12);
        let mut uv = Vec::with_capacity(vcount as usize * 8);
        let mut col_pal = Vec::with_capacity(vcount as usize * 16);
        let mut col_decorr = Vec::with_capacity(vcount as usize * 16);
        let mut joints = Vec::with_capacity(vcount as usize * 4);
        let mut weights = Vec::with_capacity(vcount as usize * 8);
        for r in 0..side_y {
            let y = r as f32 / (side_y - 1) as f32;
            for c in 0..side_x {
                let x = c as f32 / (side_x - 1) as f32;
                let z = (x * 5.0).sin() * (y * 5.0).cos() * 0.4;
                for v in [x * 4.0 - 2.0, y * 3.0 - 1.5, z] {
                    pos.extend_from_slice(&v.to_le_bytes());
                }
                let nx = -(x * 5.0).cos() * 0.3;
                let ny = (y * 5.0).sin() * 0.3;
                let nz = 1.0f32;
                let inv = 1.0 / libm_sqrt(nx * nx + ny * ny + nz * nz);
                for v in [nx * inv, ny * inv, nz * inv] {
                    norm.extend_from_slice(&v.to_le_bytes());
                }
                for v in [x, y] {
                    uv.extend_from_slice(&v.to_le_bytes());
                }
                let pc = pal_colors[((r / 2) * 3 + (c / 4)) & 7];
                for v in pc {
                    col_pal.extend_from_slice(&v.to_le_bytes());
                }
                // Strongly correlated grayscale ramp so RGB channel decorrelation wins.
                let idx = r * side_x + c;
                let g = (idx as f32) / ((vcount - 1) as f32);
                for v in [g, g, g, 1.0] {
                    col_decorr.extend_from_slice(&v.to_le_bytes());
                }
                joints.extend_from_slice(&[
                    (r & 7) as u8,
                    (c & 7) as u8,
                    ((r + c) & 7) as u8,
                    0u8,
                ]);
                for w in [32768u16, 16384, 16383, 0] {
                    weights.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        let mut indices = Vec::new();
        for r in 0..(side_y - 1) {
            for c in 0..(side_x - 1) {
                let a = (r * side_x + c) as u16;
                let b = a + 1;
                let d = a + side_x as u16;
                let e = d + 1;
                for idx in [a, b, d, b, e, d] {
                    indices.extend_from_slice(&idx.to_le_bytes());
                }
            }
        }

        let make_attrs = || {
            alloc::vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: pos.clone(),
                },
                AttrStream {
                    name: String::from("NORMAL"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: norm.clone(),
                },
                AttrStream {
                    name: String::from("TEXCOORD_0"),
                    comp_type: 5126,
                    ncomp: 2,
                    normalized: false,
                    count: vcount,
                    bytes: uv.clone(),
                },
                AttrStream {
                    name: String::from("COLOR_0"),
                    comp_type: 5126,
                    ncomp: 4,
                    normalized: false,
                    count: vcount,
                    bytes: col_pal.clone(),
                },
                AttrStream {
                    name: String::from("COLOR_1"),
                    comp_type: 5126,
                    ncomp: 4,
                    normalized: false,
                    count: vcount,
                    bytes: col_decorr.clone(),
                },
                AttrStream {
                    name: String::from("JOINTS_0"),
                    comp_type: 5121,
                    ncomp: 4,
                    normalized: false,
                    count: vcount,
                    bytes: joints.clone(),
                },
                AttrStream {
                    name: String::from("WEIGHTS_0"),
                    comp_type: 5123,
                    ncomp: 4,
                    normalized: true,
                    count: vcount,
                    bytes: weights.clone(),
                },
            ]
        };

        let mesh = GlbMesh {
            file_bytes: 0,
            json_bytes: 0,
            bin_bytes: 0,
            image_bytes: 0,
            mesh_bytes: 0,
            other_view_bytes: 0,
            scene_stats: Default::default(),
            prims: alloc::vec![
                PrimMesh {
                    vertex_count: vcount,
                    index_count: (indices.len() / 2) as u32,
                    index_comp_type: 5123,
                    mode: 4,
                    attrs: make_attrs(),
                    indices,
                },
                PrimMesh {
                    vertex_count: vcount,
                    index_count: 0,
                    index_comp_type: 0,
                    mode: 4,
                    attrs: make_attrs(),
                    indices: Vec::new(),
                },
            ],
            scene: None,
        };

        let opts = EncodeOptions {
            pos_bits: 14,
            normal_precision: NormalPrecision::Bits8,
            ..EncodeOptions::default()
        };
        let smp = encode_with_options(&mesh, &opts).expect("encode");
        let dec = decode(&smp).expect("decode");
        let qmesh = decode_quantized(&smp).expect("decode_quantized");

        assert_eq!(qmesh.prims.len(), dec.prims.len());
        let mut saw_quant_plain = false;
        let mut saw_quant_decorr = false;
        let mut saw_oct = false;
        let mut saw_palette = false;
        let mut saw_raw = false;

        for (qp, dp) in qmesh.prims.iter().zip(dec.prims.iter()) {
            assert_eq!(qp.vertex_count, dp.vertex_count);
            assert_eq!(qp.index_count, dp.index_count);
            assert_eq!(qp.index_comp_type, dp.index_comp_type);
            assert_eq!(qp.mode, dp.mode);
            assert_eq!(qp.indices, dp.indices);
            assert_eq!(qp.attrs.len(), dp.attrs.len());

            for (qa, da) in qp.attrs.iter().zip(dp.attrs.iter()) {
                assert_eq!(qa.name, da.name);
                assert_eq!(qa.comp_type, da.comp_type);
                assert_eq!(qa.ncomp, da.ncomp);
                assert_eq!(qa.normalized, da.normalized);
                assert_eq!(qa.count, da.count);

                match &qa.data {
                    QuantizedAttrData::Quant16Soa { decorr, .. } => {
                        if *decorr {
                            saw_quant_decorr = true;
                        } else {
                            saw_quant_plain = true;
                        }
                    }
                    QuantizedAttrData::OctNormal { .. } => saw_oct = true,
                    QuantizedAttrData::PaletteF32 { .. } => saw_palette = true,
                    QuantizedAttrData::RawBytes(_) => saw_raw = true,
                }

                let unpacked = reference_unpack_quantized_attr(qa);
                match &qa.data {
                    QuantizedAttrData::OctNormal { .. } => {
                        let fa = f32s(&unpacked).unwrap();
                        let fb = f32s(&da.bytes).unwrap();
                        assert_eq!(fa.len(), fb.len());
                        for (k, (&a, &b)) in fa.iter().zip(fb.iter()).enumerate() {
                            assert!(
                                (a - b).abs() <= 1e-5,
                                "attr {} elem {k}: quantized unpack {a} vs decode {b}",
                                qa.name
                            );
                        }
                    }
                    _ => {
                        assert_eq!(unpacked, da.bytes, "attr {} bit-exact mismatch", qa.name);
                    }
                }
            }
        }

        assert!(saw_quant_plain, "expected Quant16Soa (decorr=false)");
        assert!(saw_quant_decorr, "expected Quant16Soa (decorr=true)");
        assert!(saw_oct, "expected OctNormal");
        assert!(saw_palette, "expected PaletteF32");
        assert!(saw_raw, "expected RawBytes (JOINTS_0/WEIGHTS_0)");

        // Also exercise the single-prim parallel decode_quantized path (>= 4096 vertices).
        let big_n = 4224u32;
        let mut big_pos = Vec::with_capacity(big_n as usize * 12);
        let mut big_norm = Vec::with_capacity(big_n as usize * 12);
        for k in 0..big_n {
            let t = k as f32 * 0.01;
            for v in [t, t.sin(), t.cos()] {
                big_pos.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0f32, 0.0, 1.0] {
                big_norm.extend_from_slice(&v.to_le_bytes());
            }
        }
        let big_mesh = GlbMesh {
            file_bytes: 0,
            json_bytes: 0,
            bin_bytes: 0,
            image_bytes: 0,
            mesh_bytes: 0,
            other_view_bytes: 0,
            scene_stats: Default::default(),
            prims: alloc::vec![PrimMesh {
                vertex_count: big_n,
                index_count: 0,
                index_comp_type: 0,
                mode: 4,
                attrs: alloc::vec![
                    AttrStream {
                        name: String::from("POSITION"),
                        comp_type: 5126,
                        ncomp: 3,
                        normalized: false,
                        count: big_n,
                        bytes: big_pos,
                    },
                    AttrStream {
                        name: String::from("NORMAL"),
                        comp_type: 5126,
                        ncomp: 3,
                        normalized: false,
                        count: big_n,
                        bytes: big_norm,
                    },
                ],
                indices: Vec::new(),
            }],
            scene: None,
        };
        let big_smp = encode(&big_mesh).expect("encode big");
        let big_dec = decode(&big_smp).expect("decode big");
        let big_q = decode_quantized(&big_smp).expect("decode_quantized big");
        assert_eq!(big_q.prims.len(), 1);
        for (qa, da) in big_q.prims[0].attrs.iter().zip(big_dec.prims[0].attrs.iter()) {
            let unpacked = reference_unpack_quantized_attr(qa);
            match &qa.data {
                QuantizedAttrData::OctNormal { .. } => {
                    let fa = f32s(&unpacked).unwrap();
                    let fb = f32s(&da.bytes).unwrap();
                    for (&a, &b) in fa.iter().zip(fb.iter()) {
                        assert!((a - b).abs() <= 1e-5);
                    }
                }
                _ => assert_eq!(unpacked, da.bytes),
            }
        }
    }

    #[test]
    fn preflight_decode_budget_rejects_oversized_multi_prim_stream() {
        // Craft a tiny SMP4 mesh section with 10 primitives each declaring 10M vec4 f32 verts
        // (~1.6 GiB aggregate output > MAX_DECODE_BYTES) without allocating any payload.
        let nprims = 10u32;
        let mut mesh_sec = Vec::new();
        for _ in 0..nprims {
            write_u32_le(&mut mesh_sec, 10_000_000); // vertex_count
            write_u32_le(&mut mesh_sec, 0); // index_count
            write_u16_le(&mut mesh_sec, 0); // index_comp_type
            mesh_sec.push(4); // mode
            mesh_sec.push(1); // nattr
            mesh_sec.push(0); // IDX_EMPTY
            write_u32_le(&mut mesh_sec, 0); // idx_plen
            mesh_sec.push(8); // name_len
            mesh_sec.extend_from_slice(b"POSITION");
            write_u16_le(&mut mesh_sec, 5126); // f32
            mesh_sec.push(4); // ncomp = 4 -> 160 MB/prim
            mesh_sec.push(0); // flags
            mesh_sec.push(0); // codec
            write_u32_le(&mut mesh_sec, 0); // attr_plen
        }
        let mut wire = Vec::with_capacity(HEADER_LEN + mesh_sec.len());
        wire.extend_from_slice(MAGIC);
        wire.push(VERSION);
        wire.push(0);
        wire.push(16);
        wire.push(10);
        write_u32_le(&mut wire, nprims);
        write_u64_le(&mut wire, mesh_sec.len() as u64);
        write_u64_le(&mut wire, 0);
        let crc = crc32c(&wire[0..28]);
        write_u32_le(&mut wire, crc);
        wire.extend_from_slice(&mesh_sec);

        assert_eq!(decode(&wire).unwrap_err(), "decode budget");
        assert_eq!(decode_quantized(&wire).unwrap_err(), "decode budget");
    }
}
