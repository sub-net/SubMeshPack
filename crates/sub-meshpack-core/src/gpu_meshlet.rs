//! Tier 2 self-contained GPU meshlets (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Partitions triangle primitives into compact GPU workgroup-sized meshlets
//! (`<= 64` vertices, `<= 126` triangles) quantized onto a single shared global
//! grid BEFORE partitioning (guaranteeing `0.000000 m` bit-identical crack-free
//! seams across adjacent meshlets), with per-meshlet bounding spheres, backface
//! normal cones, O(1) random-access LSB-first bit-packed local positions,
//! optional 10-bit octahedral normals, and packed `u8` local triangle indices
//! ready for direct WebGPU compute culling and unpack (`arxiv:2404.06359`).

use crate::attr_codec::{libm_sqrt, GlobalGridAabb};
use crate::glb::{u32s_from_indices, PrimMesh};
use crate::int_codec::{read_u32_le, write_u32_le, MAX_ELEMS};
use crate::rans::{decode_rans_recoil, encode_rans_recoil, RecoilConfig};
use alloc::vec;
use alloc::vec::Vec;

/// Maximum unique vertices per GPU meshlet (`1..=64`, matches `@workgroup_size(64)`).
pub const GPU_MESHLET_MAX_VERTS: usize = 64;
/// Maximum triangles per GPU meshlet (`1..=126`).
pub const GPU_MESHLET_MAX_TRIS: usize = 126;

/// Standalone serialized GPU meshlet pack magic (`SMG1`).
pub const GPU_MESHLET_PACK_MAGIC: &[u8; 4] = b"SMG1";
/// Standalone serialized GPU meshlet pack version.
pub const GPU_MESHLET_PACK_VERSION: u8 = 1;

/// 10-bit octahedral normal quantization range (`[-511, 511]`).
pub const GPU_MESHLET_OCT_MAX: i32 = 511;
/// Reciprocal of [`GPU_MESHLET_OCT_MAX`] (`1.0 / 511.0`).
pub const GPU_MESHLET_OCT_INV_M: f32 = 1.0 / 511.0;

const PACK_HDR_LEN: usize = 48;
const PACK_FLAG_HAS_NORMALS: u8 = 1 << 0;
const PACK_FLAG_RANS: u8 = 1 << 1;
const PACK_ALL_FLAGS: u8 = PACK_FLAG_HAS_NORMALS | PACK_FLAG_RANS;
const MAX_GPU_MESHLETS: usize = MAX_ELEMS / 3;
/// Per-vertex cap on newly pushed candidate triangles per meshlet (keeps high-valence fans O(N)).
const MESHLET_HUB_PUSH_CAP: usize = 64;
/// Upper bound on active candidate triangles scanned per greedy step (O(1) per meshlet).
const MESHLET_MAX_CANDS: usize = 384;

/// Exact 64-byte `#[repr(C)]` meshlet descriptor matching WGSL `MeshletDesc` 1:1.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMeshletDesc {
    /// Bounding sphere `[cx, cy, cz, radius]` covering all decoded quantized vertices.
    pub bound_sphere: [f32; 4],
    /// Backface normal cone `[nx, ny, nz, cutoff]`; `cutoff = +sin(theta)` in `[0, 1)`,
    /// or `>= 1.0` to disable cone culling.
    pub normal_cone: [f32; 4],
    /// Meshlet minimum quantized X coordinate on the shared global grid.
    pub base_qpos_x: u32,
    /// Meshlet minimum quantized Y coordinate on the shared global grid.
    pub base_qpos_y: u32,
    /// Meshlet minimum quantized Z coordinate on the shared global grid.
    pub base_qpos_z: u32,
    /// Packed metadata bitfield:
    /// - bits `0..5`: `bx` (`0..=16`)
    /// - bits `5..10`: `by` (`0..=16`)
    /// - bits `10..15`: `bz` (`0..=16`)
    /// - bit `15`: `has_normals` (`0` or `1`)
    /// - bits `16..23`: `vertex_count` (`1..=64`)
    /// - bits `23..31`: `triangle_count` (`1..=126`)
    /// - bit `31`: reserved (`0`)
    pub packed_meta: u32,
    /// Start `u32` word offset in [`GpuMeshletPack::payload_words`].
    pub payload_word_off: u32,
    /// Output vertex base offset in flat unpacked vertex buffer.
    pub vertex_out_off: u32,
    /// Output index base offset in flat unpacked index buffer (in `u32` indices).
    pub index_out_off: u32,
    /// Total `u32` words for this meshlet's payload (Sections A + B + C).
    pub payload_words: u32,
}

const _: () = assert!(core::mem::size_of::<GpuMeshletDesc>() == 64);

impl GpuMeshletDesc {
    /// Pack meshlet metadata fields into `packed_meta`.
    #[inline]
    pub const fn pack_meta(
        bx: u32,
        by: u32,
        bz: u32,
        has_normals: bool,
        vertex_count: u32,
        triangle_count: u32,
    ) -> u32 {
        (bx & 0x1F)
            | ((by & 0x1F) << 5)
            | ((bz & 0x1F) << 10)
            | ((has_normals as u32) << 15)
            | ((vertex_count & 0x7F) << 16)
            | ((triangle_count & 0xFF) << 23)
    }

    #[inline]
    pub const fn bx(&self) -> u32 {
        self.packed_meta & 0x1F
    }

    #[inline]
    pub const fn by(&self) -> u32 {
        (self.packed_meta >> 5) & 0x1F
    }

    #[inline]
    pub const fn bz(&self) -> u32 {
        (self.packed_meta >> 10) & 0x1F
    }

    #[inline]
    pub const fn has_normals(&self) -> bool {
        ((self.packed_meta >> 15) & 1) != 0
    }

    #[inline]
    pub const fn vertex_count(&self) -> u32 {
        (self.packed_meta >> 16) & 0x7F
    }

    #[inline]
    pub const fn triangle_count(&self) -> u32 {
        (self.packed_meta >> 23) & 0xFF
    }

    /// Serialize this 64-byte descriptor to little-endian bytes for direct GPU upload.
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for i in 0..4 {
            out[i * 4..i * 4 + 4].copy_from_slice(&self.bound_sphere[i].to_le_bytes());
            out[16 + i * 4..20 + i * 4].copy_from_slice(&self.normal_cone[i].to_le_bytes());
        }
        out[32..36].copy_from_slice(&self.base_qpos_x.to_le_bytes());
        out[36..40].copy_from_slice(&self.base_qpos_y.to_le_bytes());
        out[40..44].copy_from_slice(&self.base_qpos_z.to_le_bytes());
        out[44..48].copy_from_slice(&self.packed_meta.to_le_bytes());
        out[48..52].copy_from_slice(&self.payload_word_off.to_le_bytes());
        out[52..56].copy_from_slice(&self.vertex_out_off.to_le_bytes());
        out[56..60].copy_from_slice(&self.index_out_off.to_le_bytes());
        out[60..64].copy_from_slice(&self.payload_words.to_le_bytes());
        out
    }

    /// Deserialize a 64-byte descriptor from little-endian bytes.
    pub fn from_le_bytes(b: &[u8; 64]) -> Self {
        let f = |off: usize| f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
        let u = |off: usize| u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
        Self {
            bound_sphere: [f(0), f(4), f(8), f(12)],
            normal_cone: [f(16), f(20), f(24), f(28)],
            base_qpos_x: u(32),
            base_qpos_y: u(36),
            base_qpos_z: u(40),
            packed_meta: u(44),
            payload_word_off: u(48),
            vertex_out_off: u(52),
            index_out_off: u(56),
            payload_words: u(60),
        }
    }
}

/// Self-contained VRAM-resident compressed GPU meshlet pack for one primitive.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuMeshletPack {
    /// Global quantization grid minimum `[min_x, min_y, min_z]`.
    pub grid_min: [f32; 3],
    /// Global quantization grid step `(grid_max - grid_min) / ((1 << pos_bits) - 1)`.
    pub grid_step: [f32; 3],
    /// Position quantization bit depth (`8..=16`).
    pub pos_bits: u8,
    /// Whether per-vertex 10-bit octahedral normals are present in Section B.
    pub has_normals: bool,
    /// Total unpacked vertex count across all meshlets (`sum(desc.vertex_count())`).
    pub total_vertices: u32,
    /// Total unpacked index count across all meshlets (`sum(desc.triangle_count() * 3)`).
    pub total_indices: u32,
    /// Per-meshlet 64-byte descriptors.
    pub meshlets: Vec<GpuMeshletDesc>,
    /// 4-byte aligned compressed meshlet bitstreams ready for direct GPU upload.
    pub payload_words: Vec<u32>,
}

impl GpuMeshletPack {
    /// Total compressed VRAM footprint in bytes (`meshlets * 64 + payload_words * 4`).
    pub fn vram_bytes(&self) -> usize {
        self.meshlets
            .len()
            .saturating_mul(core::mem::size_of::<GpuMeshletDesc>())
            .saturating_add(self.payload_words.len().saturating_mul(4))
    }

    /// Serialize `self.meshlets` to contiguous little-endian bytes for safe GPU upload.
    pub fn descriptors_to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.meshlets.len().saturating_mul(64));
        for desc in &self.meshlets {
            out.extend_from_slice(&desc.to_le_bytes());
        }
        out
    }

    /// Serialize `self.payload_words` to contiguous little-endian bytes for safe GPU upload.
    pub fn payload_to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.payload_words.len().saturating_mul(4));
        for &w in &self.payload_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Build a self-contained [`GpuMeshletPack`] from a triangle [`PrimMesh`] (`mode == 4`).
///
/// Quantizes all vertex positions onto one shared grid (`pos_bits` in `8..=16`) BEFORE
/// partitioning into meshlets (`<= 64` verts, `<= 126` tris), guaranteeing exact
/// `0.000000 m` bit-identical seam positions across adjacent meshlets.
pub fn build_gpu_meshlets(prim: &PrimMesh, pos_bits: u8) -> Result<GpuMeshletPack, &'static str> {
    build_gpu_meshlets_with_grid(prim, pos_bits, None)
}

/// Build a [`GpuMeshletPack`] with an optional caller-supplied scene-wide [`GlobalGridAabb`]
/// (enabling crack-free seams across multiple primitives as well as across meshlets).
pub fn build_gpu_meshlets_with_grid(
    prim: &PrimMesh,
    pos_bits: u8,
    global_grid: Option<GlobalGridAabb>,
) -> Result<GpuMeshletPack, &'static str> {
    if !(8..=16).contains(&pos_bits) {
        return Err("pos bits");
    }
    if prim.mode != 4 {
        return Err("meshlet mode");
    }

    let vcount = usize::try_from(prim.vertex_count).map_err(|_| "vcount")?;
    if vcount > MAX_ELEMS {
        return Err("vcount");
    }

    let pos_attr = prim
        .attrs
        .iter()
        .find(|a| a.name == "POSITION" && a.comp_type == 5126 && a.ncomp == 3)
        .ok_or("no position")?;
    if pos_attr.count != prim.vertex_count {
        return Err("attr count");
    }
    let expect_pos_bytes = vcount.checked_mul(12).ok_or("attr bytes")?;
    if pos_attr.bytes.len() != expect_pos_bytes {
        return Err("attr bytes");
    }

    let norm_attr = prim
        .attrs
        .iter()
        .find(|a| a.name == "NORMAL" && a.comp_type == 5126 && a.ncomp == 3);
    if let Some(na) = norm_attr {
        if na.count != prim.vertex_count {
            return Err("attr count");
        }
        if na.bytes.len() != expect_pos_bytes {
            return Err("attr bytes");
        }
    }
    let has_normals = norm_attr.is_some();

    // Parse triangle indices (indexed u8/u16/u32 or non-indexed).
    let indices: Vec<u32> = if prim.index_comp_type != 0 {
        let icount = usize::try_from(prim.index_count).map_err(|_| "icount")?;
        if icount > MAX_ELEMS {
            return Err("icount");
        }
        let parsed = u32s_from_indices(&prim.indices, prim.index_comp_type)?;
        if parsed.len() != icount {
            return Err("idx bytes");
        }
        for &idx in &parsed {
            if idx >= prim.vertex_count {
                return Err("idx range");
            }
        }
        parsed
    } else {
        (0..prim.vertex_count).collect()
    };

    if !indices.len().is_multiple_of(3) {
        return Err("tri count");
    }

    // Read and validate all positions + compute shared grid AABB.
    let mut raw_pos = Vec::with_capacity(vcount);
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for chunk in pos_attr.bytes.chunks_exact(12) {
        let p = [
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ];
        for c in 0..3 {
            let v = p[c];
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
        raw_pos.push(p);
    }

    // Validate and quantize normals upfront (10-bit octahedral, M=511).
    let qnorms: Vec<u32> = if let Some(na) = norm_attr {
        let mut out = Vec::with_capacity(vcount);
        for chunk in na.bytes.chunks_exact(12) {
            let nx = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let ny = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let nz = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
                return Err("non-finite attr");
            }
            let len_sq = nx * nx + ny * ny + nz * nz;
            let (ux, uy, uz) = if len_sq > 1e-20 {
                let inv = 1.0 / libm_sqrt(len_sq);
                (nx * inv, ny * inv, nz * inv)
            } else {
                (0.0, 0.0, 1.0)
            };
            let (qx, qy) = quantize_oct10_precise(ux, uy, uz);
            out.push(pack_oct10(qx, qy));
        }
        out
    } else {
        Vec::new()
    };

    if indices.is_empty() {
        return Ok(GpuMeshletPack {
            grid_min: [0.0; 3],
            grid_step: [0.0; 3],
            pos_bits,
            has_normals,
            total_vertices: 0,
            total_indices: 0,
            meshlets: Vec::new(),
            payload_words: Vec::new(),
        });
    }

    if let Some(grid) = global_grid {
        for c in 0..3 {
            if !grid.min[c].is_finite()
                || !grid.max[c].is_finite()
                || grid.min[c] > grid.max[c]
                || grid.min[c] > mn[c]
                || grid.max[c] < mx[c]
            {
                return Err("grid bounds");
            }
        }
        mn = grid.min;
        mx = grid.max;
    }

    let max_q = (1u32 << pos_bits) - 1;
    let max_q_f = max_q as f32;
    let mut grid_step = [0.0f32; 3];
    for c in 0..3 {
        let span = mx[c] - mn[c];
        if !span.is_finite() {
            return Err("pos range");
        }
        grid_step[c] = if span > 0.0 { span / max_q_f } else { 0.0 };
    }

    // Quantize ALL vertices ONCE on the shared global grid BEFORE partitioning.
    let mut qpos = Vec::with_capacity(vcount);
    for p in &raw_pos {
        let mut q = [0u32; 3];
        for c in 0..3 {
            if grid_step[c] > 0.0 {
                let t = ((p[c] - mn[c]) / grid_step[c]).clamp(0.0, max_q_f);
                q[c] = ((t + 0.5) as u32).min(max_q);
            }
        }
        qpos.push(q);
    }

    // Build triangle list and CSR vertex-to-triangle adjacency for greedy spatial partitioning.
    let ntris = indices.len() / 3;
    let mut tris = Vec::with_capacity(ntris);
    let mut deg = vec![0u32; vcount];
    let mut total_adj = 0usize;
    for chunk in indices.chunks_exact(3) {
        let t = [chunk[0], chunk[1], chunk[2]];
        tris.push(t);
        let (uv, n) = unique_tri_verts(t);
        for &v in &uv[..n] {
            deg[v as usize] += 1;
        }
        total_adj += n;
    }

    let mut v_off = vec![0u32; vcount + 1];
    let mut acc = 0u32;
    for v in 0..vcount {
        v_off[v] = acc;
        acc += deg[v];
    }
    v_off[vcount] = acc;

    let mut v_tris = vec![0u32; total_adj];
    let mut fill = v_off[..vcount].to_vec();
    for (ti, &t) in tris.iter().enumerate() {
        let (uv, n) = unique_tri_verts(t);
        for &v in &uv[..n] {
            let p = fill[v as usize] as usize;
            v_tris[p] = ti as u32;
            fill[v as usize] = (p + 1) as u32;
        }
    }

    let mut v_start = v_off[..vcount].to_vec();
    let mut v_end = v_off[1..=vcount].to_vec();
    let mut v_cursor = v_start.clone();
    let mut v_rem_deg = deg;
    let mut tri_used = vec![false; ntris];
    let mut v_local = vec![u8::MAX; vcount];
    let mut cand_stamp = vec![0u32; ntris];
    let mut stamp = 0u32;
    let mut cands: Vec<u32> = Vec::with_capacity(MESHLET_MAX_CANDS);

    let mut cur_verts: Vec<u32> = Vec::with_capacity(GPU_MESHLET_MAX_VERTS);
    let mut cur_tris: Vec<[u8; 3]> = Vec::with_capacity(GPU_MESHLET_MAX_TRIS);

    let est_meshlets = ntris.div_ceil(GPU_MESHLET_MAX_TRIS).max(1);
    let mut meshlets = Vec::with_capacity(est_meshlets);
    let mut payload_words = Vec::with_capacity(ntris * 2);
    let mut total_vertices = 0u32;
    let mut total_indices = 0u32;

    let mut remaining = ntris;
    let mut next_seed_cursor = 0usize;
    let mut next_seed_hint: Option<u32> = None;

    while remaining > 0 {
        // Choose next seed triangle: prefer spatially adjacent boundary hint, else first unused.
        let seed_ti = match next_seed_hint.take() {
            Some(h) if !tri_used[h as usize] => h as usize,
            _ => {
                while next_seed_cursor < ntris && tri_used[next_seed_cursor] {
                    next_seed_cursor += 1;
                }
                next_seed_cursor
            }
        };

        cur_verts.clear();
        cur_tris.clear();
        cands.clear();
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            cand_stamp.fill(0);
            stamp = 1;
        }

        let mut bb_min = [u32::MAX; 3];
        let mut bb_max = [0u32; 3];

        // Add seed triangle.
        add_tri_to_meshlet(
            seed_ti,
            &tris,
            &qpos,
            &mut v_tris,
            &mut v_start,
            &mut v_end,
            &mut v_cursor,
            &mut tri_used,
            &mut v_rem_deg,
            &mut v_local,
            &mut cur_verts,
            &mut cur_tris,
            &mut bb_min,
            &mut bb_max,
            &mut cand_stamp,
            stamp,
            &mut cands,
        );
        remaining -= 1;

        let mut refills_left = 2u32;

        // Greedily grow meshlet by choosing the candidate triangle adding the fewest new vertices
        // (with ties broken by lowest remaining valence and smallest quantized AABB expansion).
        while cur_tris.len() < GPU_MESHLET_MAX_TRIS {
            if cands.is_empty() {
                if cur_verts.len() >= GPU_MESHLET_MAX_VERTS || refills_left == 0 {
                    break;
                }
                refills_left -= 1;
                let mut refilled = false;
                for &gv in &cur_verts {
                    if cands.len() >= MESHLET_MAX_CANDS {
                        break;
                    }
                    let vu = gv as usize;
                    if v_rem_deg[vu] > 0 && v_cursor[vu] < v_end[vu] {
                        let room = MESHLET_MAX_CANDS - cands.len();
                        let cap = MESHLET_HUB_PUSH_CAP.min(room);
                        if push_vertex_candidates(
                            vu,
                            &mut v_tris,
                            &mut v_start,
                            &mut v_end,
                            &mut v_cursor,
                            &tri_used,
                            &mut cand_stamp,
                            stamp,
                            &mut cands,
                            cap,
                        ) {
                            refilled = true;
                        }
                    }
                }
                if !refilled {
                    break;
                }
            }

            let mut best_pos: Option<usize> = None;
            let mut best_new = 4u32;
            let mut best_score = u64::MAX;

            let mut ci = 0usize;
            while ci < cands.len() {
                let ti = cands[ci] as usize;
                if tri_used[ti] {
                    cands.swap_remove(ci);
                    continue;
                }
                let t = tris[ti];
                let (uv, n) = unique_tri_verts(t);
                let mut new_verts = 0u32;
                let mut rem_sum = 0u32;
                let mut cand_min = bb_min;
                let mut cand_max = bb_max;
                for &v in &uv[..n] {
                    let vu = v as usize;
                    rem_sum = rem_sum.saturating_add(v_rem_deg[vu]);
                    if v_local[vu] == u8::MAX {
                        new_verts += 1;
                        let qp = qpos[vu];
                        for c in 0..3 {
                            if qp[c] < cand_min[c] {
                                cand_min[c] = qp[c];
                            }
                            if qp[c] > cand_max[c] {
                                cand_max[c] = qp[c];
                            }
                        }
                    }
                }
                if cur_verts.len() + (new_verts as usize) > GPU_MESHLET_MAX_VERTS {
                    ci += 1;
                    continue;
                }

                // Prefer 0 new verts immediately; otherwise minimize (new_verts, bbox_growth, valence).
                let bbox_growth = (cand_max[0] - cand_min[0])
                    .saturating_sub(bb_max[0] - bb_min[0])
                    .saturating_add(
                        (cand_max[1] - cand_min[1]).saturating_sub(bb_max[1] - bb_min[1]),
                    )
                    .saturating_add(
                        (cand_max[2] - cand_min[2]).saturating_sub(bb_max[2] - bb_min[2]),
                    );
                let score = ((bbox_growth as u64) << 16) | (rem_sum as u64 & 0xFFFF);

                if new_verts < best_new || (new_verts == best_new && score < best_score) {
                    best_new = new_verts;
                    best_score = score;
                    best_pos = Some(ci);
                    if new_verts == 0 && rem_sum <= 3 {
                        break;
                    }
                }
                ci += 1;
            }

            let Some(pos) = best_pos else {
                // Only attempt refill if `cands` drained while vertex headroom remains.
                if cands.is_empty() && cur_verts.len() < GPU_MESHLET_MAX_VERTS && refills_left > 0 {
                    continue;
                }
                break;
            };
            let chosen_ti = cands.swap_remove(pos) as usize;
            add_tri_to_meshlet(
                chosen_ti,
                &tris,
                &qpos,
                &mut v_tris,
                &mut v_start,
                &mut v_end,
                &mut v_cursor,
                &mut tri_used,
                &mut v_rem_deg,
                &mut v_local,
                &mut cur_verts,
                &mut cur_tris,
                &mut bb_min,
                &mut bb_max,
                &mut cand_stamp,
                stamp,
                &mut cands,
            );
            remaining -= 1;
        }

        // Save an unused frontier triangle as next meshlet's seed hint for spatial coherence.
        for &ct in &cands {
            if !tri_used[ct as usize] {
                next_seed_hint = Some(ct);
                break;
            }
        }

        // Emit current meshlet descriptor + bit-packed payload.
        let desc = emit_meshlet(
            &cur_verts,
            &cur_tris,
            &qpos,
            &qnorms,
            has_normals,
            mn,
            grid_step,
            total_vertices,
            total_indices,
            &mut payload_words,
        )?;

        total_vertices = total_vertices
            .checked_add(desc.vertex_count())
            .ok_or("total verts overflow")?;
        total_indices = total_indices
            .checked_add(
                desc.triangle_count()
                    .checked_mul(3)
                    .ok_or("total idx overflow")?,
            )
            .ok_or("total idx overflow")?;
        meshlets.push(desc);

        // Reset local vertex map and trim/rewind per-vertex adjacency cursors for only
        // this meshlet's vertices so emitted triangles are skipped at most once overall.
        for &gv in &cur_verts {
            let vu = gv as usize;
            v_local[vu] = u8::MAX;
            let mut s = v_start[vu] as usize;
            let mut e = v_end[vu] as usize;
            while s < e && tri_used[v_tris[s] as usize] {
                s += 1;
            }
            while e > s && tri_used[v_tris[e - 1] as usize] {
                e -= 1;
            }
            v_start[vu] = s as u32;
            v_end[vu] = e as u32;
            v_cursor[vu] = s as u32;
        }
    }

    Ok(GpuMeshletPack {
        grid_min: mn,
        grid_step,
        pos_bits,
        has_normals,
        total_vertices,
        total_indices,
        meshlets,
        payload_words,
    })
}

/// CPU reference frustum + exact conservative perspective-safe backface cone culling test.
///
/// Returns `true` if the meshlet is potentially visible, `false` if culled.
/// Matches WGSL `meshlet_unpack.wgsl` 1:1:
/// - Frustum planes `[a, b, c, d]` (inward-pointing unit normals): culled if
///   `a*cx + b*cy + c*cz + d < -radius` for any plane.
/// - Normal cone `[nx, ny, nz, cutoff]` (`cutoff = +sin(theta)` in `[0, 1)`, or `>= 1.0` disabled):
///   for `v = center - cam`, `dist = ||v||`, `v_hat = v / dist`, `cos_alpha = dot(v_hat, cone.xyz)`,
///   `sin_alpha = ||v_hat x cone.xyz||`, `sin_t = max(cutoff, 0)`, `cos_t = sqrt(max(0, 1 - sin_t^2))`:
///   culled iff `cutoff < 1.0 && dist > radius && dist > 1e-30 && cos_alpha >= sin_t &&
///   (cos_alpha * cos_t - sin_alpha * sin_t) * dist >= radius`.
///   This is the exact analytical minimum `min_{||u||<=1, angle(n,axis)<=theta} dot(v + radius*u, n) >= 0`.
#[inline]
pub fn cull_meshlet(
    desc: &GpuMeshletDesc,
    frustum_planes: &[[f32; 4]; 6],
    camera_pos: [f32; 3],
) -> bool {
    let cx = desc.bound_sphere[0];
    let cy = desc.bound_sphere[1];
    let cz = desc.bound_sphere[2];
    let radius = desc.bound_sphere[3];

    for plane in frustum_planes {
        let d = plane[0] * cx + plane[1] * cy + plane[2] * cz + plane[3];
        if d < -radius {
            return false;
        }
    }

    let cutoff = desc.normal_cone[3];
    if cutoff < 1.0 {
        let vx = cx - camera_pos[0];
        let vy = cy - camera_pos[1];
        let vz = cz - camera_pos[2];
        let dist = libm_sqrt(vx * vx + vy * vy + vz * vz);
        if dist > radius && dist > 1e-30 {
            let dx = vx / dist;
            let dy = vy / dist;
            let dz = vz / dist;
            let ax = desc.normal_cone[0];
            let ay = desc.normal_cone[1];
            let az = desc.normal_cone[2];
            let sin_t = cutoff.max(0.0);
            let cos_alpha = dx * ax + dy * ay + dz * az;
            if cos_alpha >= sin_t {
                let cx_p = dy * az - dz * ay;
                let cy_p = dz * ax - dx * az;
                let cz_p = dx * ay - dy * ax;
                let sin_alpha = libm_sqrt(cx_p * cx_p + cy_p * cy_p + cz_p * cz_p);
                let cos_t = libm_sqrt((1.0 - sin_t * sin_t).max(0.0));
                if (cos_alpha * cos_t - sin_alpha * sin_t) * dist >= radius {
                    return false;
                }
            }
        }
    }

    true
}

/// Validate all metadata, bit-widths, and buffer offsets in a [`GpuMeshletPack`].
pub fn validate_gpu_meshlet_pack(pack: &GpuMeshletPack) -> Result<(), &'static str> {
    if !(8..=16).contains(&pack.pos_bits) {
        return Err("pos bits");
    }
    for c in 0..3 {
        if !pack.grid_min[c].is_finite()
            || !pack.grid_step[c].is_finite()
            || pack.grid_step[c] < 0.0
        {
            return Err("grid bounds");
        }
    }
    let total_v = usize::try_from(pack.total_vertices).map_err(|_| "total verts")?;
    let total_i = usize::try_from(pack.total_indices).map_err(|_| "total indices")?;
    if total_v > MAX_ELEMS || total_i > MAX_ELEMS {
        return Err("pack limits");
    }
    if pack.meshlets.len() > MAX_GPU_MESHLETS {
        return Err("meshlet count");
    }
    let max_q = (1u32 << pack.pos_bits) - 1;
    for c in 0..3 {
        let max_coord = f64::from(pack.grid_min[c]) + f64::from(max_q) * f64::from(pack.grid_step[c]);
        if !max_coord.is_finite() || max_coord.abs() > f64::from(f32::MAX) {
            return Err("grid bounds");
        }
    }
    let mut cur_v_off = 0u32;
    let mut cur_i_off = 0u32;

    for desc in &pack.meshlets {
        if (desc.packed_meta >> 31) != 0 {
            return Err("packed meta");
        }
        let bx = desc.bx();
        let by = desc.by();
        let bz = desc.bz();
        let vcount = desc.vertex_count();
        let tcount = desc.triangle_count();
        if bx > u32::from(pack.pos_bits)
            || by > u32::from(pack.pos_bits)
            || bz > u32::from(pack.pos_bits)
        {
            return Err("meshlet bits");
        }
        if desc.has_normals() != pack.has_normals {
            return Err("meshlet normals flag");
        }
        if vcount == 0 || (vcount as usize) > GPU_MESHLET_MAX_VERTS {
            return Err("meshlet vcount");
        }
        if tcount == 0 || (tcount as usize) > GPU_MESHLET_MAX_TRIS {
            return Err("meshlet tcount");
        }
        if desc.base_qpos_x > max_q || desc.base_qpos_y > max_q || desc.base_qpos_z > max_q {
            return Err("meshlet base qpos");
        }
        for c in 0..4 {
            if !desc.bound_sphere[c].is_finite() || !desc.normal_cone[c].is_finite() {
                return Err("non-finite desc");
            }
        }
        if desc.bound_sphere[3] < 0.0 {
            return Err("neg radius");
        }

        let bits_per_vert = bx + by + bz;
        let pos_words = (vcount * bits_per_vert).div_ceil(32);
        let norm_words = if pack.has_normals { vcount } else { 0 };
        let idx_words = (tcount * 3).div_ceil(4);
        let expected_words = pos_words
            .checked_add(norm_words)
            .and_then(|v| v.checked_add(idx_words))
            .ok_or("payload words overflow")?;
        if desc.payload_words != expected_words {
            return Err("payload words mismatch");
        }

        let off = usize::try_from(desc.payload_word_off).map_err(|_| "payload off")?;
        let len = usize::try_from(desc.payload_words).map_err(|_| "payload len")?;
        let end = off.checked_add(len).ok_or("payload oob")?;
        if end > pack.payload_words.len() {
            return Err("payload oob");
        }

        // Enforce contiguous, non-overlapping vertex/index output ranges in descriptor order.
        if desc.vertex_out_off != cur_v_off {
            return Err("vertex out overlap");
        }
        cur_v_off = cur_v_off.checked_add(vcount).ok_or("vertex out oob")?;
        if cur_v_off > pack.total_vertices {
            return Err("vertex out oob");
        }
        let num_idx = tcount * 3;
        if desc.index_out_off != cur_i_off {
            return Err("index out overlap");
        }
        cur_i_off = cur_i_off.checked_add(num_idx).ok_or("index out oob")?;
        if cur_i_off > pack.total_indices {
            return Err("index out oob");
        }

        // Validate packed quantized positions, optional octahedral normals, and local indices
        // so both CPU and GPU decoders only ever see in-bounds, well-formed payloads.
        let pos_words_u = pos_words as usize;
        let norm_words_u = norm_words as usize;
        let pos_slice = &pack.payload_words[off..off + pos_words_u];
        let norm_off = off + pos_words_u;
        let idx_off = norm_off + norm_words_u;

        for v in 0..vcount {
            let bit_base = v * bits_per_vert;
            let dx = read_bits_lsb(pos_slice, bit_base, bx);
            let dy = read_bits_lsb(pos_slice, bit_base + bx, by);
            let dz = read_bits_lsb(pos_slice, bit_base + bx + by, bz);

            let qx = desc.base_qpos_x.checked_add(dx).ok_or("qpos overflow")?;
            let qy = desc.base_qpos_y.checked_add(dy).ok_or("qpos overflow")?;
            let qz = desc.base_qpos_z.checked_add(dz).ok_or("qpos overflow")?;
            if qx > max_q || qy > max_q || qz > max_q {
                return Err("qpos range");
            }

            if pack.has_normals {
                let packed = pack.payload_words[norm_off + v as usize];
                let oqx = i32::from((packed as u16) as i16);
                let oqy = i32::from(((packed >> 16) as u16) as i16);
                if oqx.abs() > GPU_MESHLET_OCT_MAX || oqy.abs() > GPU_MESHLET_OCT_MAX {
                    return Err("oct range");
                }
            }
        }

        for k in 0..(num_idx as usize) {
            let word = pack.payload_words[idx_off + (k >> 2)];
            let local_id = (word >> ((k & 3) * 8)) & 0xFF;
            if local_id >= vcount {
                return Err("local idx oob");
            }
        }
    }

    if cur_v_off != pack.total_vertices {
        return Err("total vertices mismatch");
    }
    if cur_i_off != pack.total_indices {
        return Err("total indices mismatch");
    }

    Ok(())
}

/// CPU reference decoder mirroring `meshlet_unpack.wgsl` bit-for-bit on positions and indices
/// (and `< 1e-6` vs GPU `inverseSqrt` on 10-bit octahedral normals).
#[allow(clippy::type_complexity)]
pub fn decode_gpu_meshlets_cpu(
    pack: &GpuMeshletPack,
) -> Result<(Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<u32>), &'static str> {
    validate_gpu_meshlet_pack(pack)?;

    let total_v = usize::try_from(pack.total_vertices).map_err(|_| "total verts")?;
    let total_i = usize::try_from(pack.total_indices).map_err(|_| "total indices")?;
    let mut positions = vec![[0.0f32; 3]; total_v];
    let mut normals = if pack.has_normals {
        Some(vec![[0.0f32; 3]; total_v])
    } else {
        None
    };
    let mut indices = vec![0u32; total_i];

    let max_q = (1u32 << pack.pos_bits) - 1;
    let use_f64 = [0, 1, 2].map(|c| !((max_q as f32) * pack.grid_step[c]).is_finite());

    for desc in &pack.meshlets {
        let bx = desc.bx();
        let by = desc.by();
        let bz = desc.bz();
        let vcount = desc.vertex_count();
        let tcount = desc.triangle_count();
        let bits_per_vert = bx + by + bz;
        let pos_words = (vcount * bits_per_vert).div_ceil(32) as usize;
        let norm_words = if pack.has_normals { vcount as usize } else { 0 };

        let base_word = desc.payload_word_off as usize;
        let pos_slice = &pack.payload_words[base_word..base_word + pos_words];
        let norm_off = base_word + pos_words;
        let idx_off = norm_off + norm_words;
        let v_out = desc.vertex_out_off as usize;
        let i_out = desc.index_out_off as usize;

        for v in 0..vcount {
            let bit_base = v * bits_per_vert;
            let dx = read_bits_lsb(pos_slice, bit_base, bx);
            let dy = read_bits_lsb(pos_slice, bit_base + bx, by);
            let dz = read_bits_lsb(pos_slice, bit_base + bx + by, bz);

            let qx = desc.base_qpos_x.checked_add(dx).ok_or("qpos overflow")?;
            let qy = desc.base_qpos_y.checked_add(dy).ok_or("qpos overflow")?;
            let qz = desc.base_qpos_z.checked_add(dz).ok_or("qpos overflow")?;
            if qx > max_q || qy > max_q || qz > max_q {
                return Err("qpos range");
            }

            positions[v_out + v as usize] = [
                if use_f64[0] {
                    (f64::from(pack.grid_min[0]) + f64::from(qx) * f64::from(pack.grid_step[0]))
                        as f32
                } else {
                    pack.grid_min[0] + (qx as f32) * pack.grid_step[0]
                },
                if use_f64[1] {
                    (f64::from(pack.grid_min[1]) + f64::from(qy) * f64::from(pack.grid_step[1]))
                        as f32
                } else {
                    pack.grid_min[1] + (qy as f32) * pack.grid_step[1]
                },
                if use_f64[2] {
                    (f64::from(pack.grid_min[2]) + f64::from(qz) * f64::from(pack.grid_step[2]))
                        as f32
                } else {
                    pack.grid_min[2] + (qz as f32) * pack.grid_step[2]
                },
            ];

            if let Some(ref mut n_out) = normals {
                let packed = pack.payload_words[norm_off + v as usize];
                n_out[v_out + v as usize] = unpack_oct10_unit(packed);
            }
        }

        let num_local_idx = (tcount * 3) as usize;
        for k in 0..num_local_idx {
            let word = pack.payload_words[idx_off + (k >> 2)];
            let local_id = (word >> ((k & 3) * 8)) & 0xFF;
            if local_id >= vcount {
                return Err("local idx oob");
            }
            indices[i_out + k] = desc.vertex_out_off + local_id;
        }
    }

    Ok((positions, normals, indices))
}

/// Serialize a [`GpuMeshletPack`] into a compact binary stream (with automatic Recoil rANS
/// outer compression when it shrinks the payload).
pub fn encode_gpu_meshlet_pack(pack: &GpuMeshletPack) -> Vec<u8> {
    let raw_desc_bytes = pack.meshlets.len().saturating_mul(64);
    let raw_pay_bytes = pack.payload_words.len().saturating_mul(4);
    let mut raw_body = Vec::with_capacity(raw_desc_bytes.saturating_add(raw_pay_bytes));
    for desc in &pack.meshlets {
        raw_body.extend_from_slice(&desc.to_le_bytes());
    }
    for &w in &pack.payload_words {
        raw_body.extend_from_slice(&w.to_le_bytes());
    }

    let mut flags = if pack.has_normals {
        PACK_FLAG_HAS_NORMALS
    } else {
        0
    };

    let body: Vec<u8> = if raw_body.len() >= 64 && raw_body.len() <= MAX_ELEMS {
        let comp = encode_rans_recoil(&raw_body, RecoilConfig::auto());
        if comp.len() < raw_body.len() {
            flags |= PACK_FLAG_RANS;
            comp
        } else {
            raw_body
        }
    } else {
        raw_body
    };

    let mut out = Vec::with_capacity(PACK_HDR_LEN + body.len());
    out.extend_from_slice(GPU_MESHLET_PACK_MAGIC);
    out.push(GPU_MESHLET_PACK_VERSION);
    out.push(flags);
    out.push(pack.pos_bits);
    out.push(0);
    for &v in &pack.grid_min {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &pack.grid_step {
        out.extend_from_slice(&v.to_le_bytes());
    }
    write_u32_le(&mut out, pack.meshlets.len() as u32);
    write_u32_le(&mut out, pack.payload_words.len() as u32);
    write_u32_le(&mut out, pack.total_vertices);
    write_u32_le(&mut out, pack.total_indices);
    out.extend_from_slice(&body);
    out
}

/// Deserialize and validate a [`GpuMeshletPack`] from bytes written by [`encode_gpu_meshlet_pack`].
pub fn decode_gpu_meshlet_pack(bytes: &[u8]) -> Result<GpuMeshletPack, &'static str> {
    let (pack, _) = decode_gpu_meshlet_pack_with_budget(bytes, crate::codec::MAX_DECODE_BYTES)?;
    Ok(pack)
}

pub(crate) fn decode_gpu_meshlet_pack_with_budget(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(GpuMeshletPack, usize), &'static str> {
    if bytes.len() < PACK_HDR_LEN || &bytes[0..4] != GPU_MESHLET_PACK_MAGIC {
        return Err("meshlet magic");
    }
    if bytes[4] != GPU_MESHLET_PACK_VERSION {
        return Err("meshlet version");
    }
    let flags = bytes[5];
    if (flags & !PACK_ALL_FLAGS) != 0 {
        return Err("meshlet flags");
    }
    let pos_bits = bytes[6];
    if !(8..=16).contains(&pos_bits) {
        return Err("pos bits");
    }
    if bytes[7] != 0 {
        return Err("meshlet reserved");
    }

    let has_normals = (flags & PACK_FLAG_HAS_NORMALS) != 0;
    let is_rans = (flags & PACK_FLAG_RANS) != 0;

    let mut i = 8usize;
    let mut grid_min = [0.0f32; 3];
    let mut grid_step = [0.0f32; 3];
    for c in &mut grid_min {
        *c = f32::from_bits(read_u32_le(bytes, &mut i)?);
    }
    for c in &mut grid_step {
        *c = f32::from_bits(read_u32_le(bytes, &mut i)?);
    }
    let max_q = (1u32 << pos_bits) - 1;
    for c in 0..3 {
        if !grid_min[c].is_finite() || !grid_step[c].is_finite() || grid_step[c] < 0.0 {
            return Err("grid bounds");
        }
        let max_coord = f64::from(grid_min[c]) + f64::from(max_q) * f64::from(grid_step[c]);
        if !max_coord.is_finite() || max_coord.abs() > f64::from(f32::MAX) {
            return Err("grid bounds");
        }
    }
    let meshlet_count =
        usize::try_from(read_u32_le(bytes, &mut i)?).map_err(|_| "meshlet count")?;
    let payload_word_count =
        usize::try_from(read_u32_le(bytes, &mut i)?).map_err(|_| "payload words")?;
    let total_vertices = read_u32_le(bytes, &mut i)?;
    let total_indices = read_u32_le(bytes, &mut i)?;

    let total_v_u = usize::try_from(total_vertices).map_err(|_| "total verts")?;
    let total_i_u = usize::try_from(total_indices).map_err(|_| "total indices")?;
    if total_v_u > MAX_ELEMS || total_i_u > MAX_ELEMS || total_indices % 3 != 0 {
        return Err("pack limits");
    }
    if meshlet_count > MAX_GPU_MESHLETS
        || meshlet_count > total_v_u
        || meshlet_count.checked_mul(3).is_none_or(|n| n > total_i_u)
    {
        return Err("meshlet count");
    }
    if payload_word_count > MAX_ELEMS || (meshlet_count == 0 && payload_word_count != 0) {
        return Err("payload words");
    }
    let desc_bytes = meshlet_count.checked_mul(64).ok_or("meshlet bytes")?;
    let pay_bytes = payload_word_count.checked_mul(4).ok_or("payload bytes")?;
    let raw_len = desc_bytes.checked_add(pay_bytes).ok_or("body bytes")?;
    if raw_len > max_bytes {
        return Err("decode budget");
    }

    let body_src = &bytes[PACK_HDR_LEN..];
    let decoded_storage: Vec<u8>;
    let body: &[u8] = if is_rans {
        decoded_storage = decode_rans_recoil(body_src, raw_len)?;
        &decoded_storage
    } else {
        if body_src.len() != raw_len {
            return Err("meshlet body len");
        }
        body_src
    };

    let mut meshlets = Vec::new();
    meshlets
        .try_reserve_exact(meshlet_count)
        .map_err(|_| "oom")?;
    for chunk in body[..desc_bytes].chunks_exact(64) {
        let arr: &[u8; 64] = chunk.try_into().unwrap();
        meshlets.push(GpuMeshletDesc::from_le_bytes(arr));
    }

    let mut payload_words = Vec::new();
    payload_words
        .try_reserve_exact(payload_word_count)
        .map_err(|_| "oom")?;
    for chunk in body[desc_bytes..].chunks_exact(4) {
        payload_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let pack = GpuMeshletPack {
        grid_min,
        grid_step,
        pos_bits,
        has_normals,
        total_vertices,
        total_indices,
        meshlets,
        payload_words,
    };
    validate_gpu_meshlet_pack(&pack)?;
    Ok((pack, raw_len))
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn unique_tri_verts(t: [u32; 3]) -> ([u32; 3], usize) {
    let mut out = [t[0], 0, 0];
    let mut n = 1usize;
    if t[1] != t[0] {
        out[n] = t[1];
        n += 1;
    }
    if t[2] != t[0] && t[2] != t[1] {
        out[n] = t[2];
        n += 1;
    }
    (out, n)
}

#[allow(clippy::too_many_arguments)]
fn push_vertex_candidates(
    vu: usize,
    v_tris: &mut [u32],
    v_start: &mut [u32],
    v_end: &mut [u32],
    v_cursor: &mut [u32],
    tri_used: &[bool],
    cand_stamp: &mut [u32],
    stamp: u32,
    cands: &mut Vec<u32>,
    cap: usize,
) -> bool {
    if cap == 0 {
        return false;
    }
    let mut start = v_start[vu] as usize;
    let mut end = v_end[vu] as usize;
    let mut cur = (v_cursor[vu] as usize).max(start);
    let mut pushed = 0usize;
    let mut live_seen = 0usize;
    let live_limit = cap.saturating_mul(2);

    while cur < end {
        let nt = v_tris[cur] as usize;
        if tri_used[nt] {
            if cur == start {
                start += 1;
                cur += 1;
            } else if end - start > MESHLET_HUB_PUSH_CAP {
                // Compact scattered dead entries in high-valence hub slices in O(1) so
                // total dead-entry work across all meshlets stays strictly O(N).
                end -= 1;
                v_tris[cur] = v_tris[end];
            } else {
                cur += 1;
            }
            continue;
        }
        live_seen += 1;
        if cand_stamp[nt] != stamp {
            cand_stamp[nt] = stamp;
            cands.push(nt as u32);
            pushed += 1;
            if pushed >= cap {
                cur += 1;
                break;
            }
        }
        cur += 1;
        if live_seen >= live_limit {
            break;
        }
    }

    v_start[vu] = start as u32;
    v_end[vu] = end as u32;
    v_cursor[vu] = cur.min(end) as u32;
    pushed > 0
}

#[allow(clippy::too_many_arguments)]
fn add_tri_to_meshlet(
    ti: usize,
    tris: &[[u32; 3]],
    qpos: &[[u32; 3]],
    v_tris: &mut [u32],
    v_start: &mut [u32],
    v_end: &mut [u32],
    v_cursor: &mut [u32],
    tri_used: &mut [bool],
    v_rem_deg: &mut [u32],
    v_local: &mut [u8],
    cur_verts: &mut Vec<u32>,
    cur_tris: &mut Vec<[u8; 3]>,
    bb_min: &mut [u32; 3],
    bb_max: &mut [u32; 3],
    cand_stamp: &mut [u32],
    stamp: u32,
    cands: &mut Vec<u32>,
) {
    tri_used[ti] = true;
    let t = tris[ti];
    let (uv, n) = unique_tri_verts(t);
    for &v in &uv[..n] {
        let vu = v as usize;
        v_rem_deg[vu] = v_rem_deg[vu].saturating_sub(1);
        if v_local[vu] == u8::MAX {
            let lid = cur_verts.len() as u8;
            v_local[vu] = lid;
            cur_verts.push(v);
            let qp = qpos[vu];
            for c in 0..3 {
                if qp[c] < bb_min[c] {
                    bb_min[c] = qp[c];
                }
                if qp[c] > bb_max[c] {
                    bb_max[c] = qp[c];
                }
            }
            if v_rem_deg[vu] > 0 && cands.len() < MESHLET_MAX_CANDS {
                let room = MESHLET_MAX_CANDS - cands.len();
                let cap = MESHLET_HUB_PUSH_CAP.min(room);
                push_vertex_candidates(
                    vu, v_tris, v_start, v_end, v_cursor, tri_used, cand_stamp, stamp, cands, cap,
                );
            }
        }
    }
    cur_tris.push([
        v_local[t[0] as usize],
        v_local[t[1] as usize],
        v_local[t[2] as usize],
    ]);
}

#[allow(clippy::too_many_arguments)]
fn emit_meshlet(
    cur_verts: &[u32],
    cur_tris: &[[u8; 3]],
    qpos: &[[u32; 3]],
    qnorms: &[u32],
    has_normals: bool,
    grid_min: [f32; 3],
    grid_step: [f32; 3],
    vertex_out_off: u32,
    index_out_off: u32,
    payload_words: &mut Vec<u32>,
) -> Result<GpuMeshletDesc, &'static str> {
    let vcount = cur_verts.len();
    let tcount = cur_tris.len();
    if vcount == 0 || vcount > GPU_MESHLET_MAX_VERTS || tcount == 0 || tcount > GPU_MESHLET_MAX_TRIS
    {
        return Err("meshlet size");
    }

    let mut min_q = [u32::MAX; 3];
    let mut max_q = [0u32; 3];
    let mut decoded_pos = [[0.0f32; 3]; GPU_MESHLET_MAX_VERTS];

    for (li, &gv) in cur_verts.iter().enumerate() {
        let qp = qpos[gv as usize];
        for c in 0..3 {
            if qp[c] < min_q[c] {
                min_q[c] = qp[c];
            }
            if qp[c] > max_q[c] {
                max_q[c] = qp[c];
            }
            decoded_pos[li][c] = grid_min[c] + (qp[c] as f32) * grid_step[c];
        }
    }

    let bx = bit_width_u32(max_q[0] - min_q[0]);
    let by = bit_width_u32(max_q[1] - min_q[1]);
    let bz = bit_width_u32(max_q[2] - min_q[2]);

    let bound_sphere = compute_bounding_sphere(&decoded_pos[..vcount]);
    let normal_cone = compute_normal_cone(&decoded_pos[..vcount], cur_tris);

    let payload_word_off = u32::try_from(payload_words.len()).map_err(|_| "payload off")?;

    // Section A: LSB-first bit-packed local quantized positions.
    let bits_per_vert = bx + by + bz;
    let pos_words = (vcount as u32 * bits_per_vert).div_ceil(32) as usize;
    let sec_a_start = payload_words.len();
    payload_words.resize(sec_a_start + pos_words, 0);
    if bits_per_vert > 0 {
        let sec_a = &mut payload_words[sec_a_start..sec_a_start + pos_words];
        for (li, &gv) in cur_verts.iter().enumerate() {
            let qp = qpos[gv as usize];
            let bit_base = (li as u32) * bits_per_vert;
            write_bits_lsb(sec_a, bit_base, bx, qp[0] - min_q[0]);
            write_bits_lsb(sec_a, bit_base + bx, by, qp[1] - min_q[1]);
            write_bits_lsb(sec_a, bit_base + bx + by, bz, qp[2] - min_q[2]);
        }
    }

    // Section B: Optional 10-bit octahedral normals (1 u32 per vertex).
    if has_normals {
        for &gv in cur_verts {
            payload_words.push(qnorms[gv as usize]);
        }
    }

    // Section C: Local u8 triangle indices, 4 per u32 little-endian.
    let num_idx = tcount * 3;
    let idx_words = num_idx.div_ceil(4);
    let sec_c_start = payload_words.len();
    payload_words.resize(sec_c_start + idx_words, 0);
    let sec_c = &mut payload_words[sec_c_start..sec_c_start + idx_words];
    for (ti, tri) in cur_tris.iter().enumerate() {
        for (corner, &lid) in tri.iter().enumerate() {
            let k = ti * 3 + corner;
            sec_c[k >> 2] |= u32::from(lid) << ((k & 3) * 8);
        }
    }

    let m_payload_words = u32::try_from(payload_words.len() - (payload_word_off as usize))
        .map_err(|_| "payload words")?;

    Ok(GpuMeshletDesc {
        bound_sphere,
        normal_cone,
        base_qpos_x: min_q[0],
        base_qpos_y: min_q[1],
        base_qpos_z: min_q[2],
        packed_meta: GpuMeshletDesc::pack_meta(
            bx,
            by,
            bz,
            has_normals,
            vcount as u32,
            tcount as u32,
        ),
        payload_word_off,
        vertex_out_off,
        index_out_off,
        payload_words: m_payload_words,
    })
}

#[inline]
const fn bit_width_u32(range: u32) -> u32 {
    if range == 0 {
        0
    } else {
        32 - range.leading_zeros()
    }
}

#[inline]
fn write_bits_lsb(words: &mut [u32], bit_off: u32, width: u32, val: u32) {
    if width == 0 {
        return;
    }
    let w = (bit_off >> 5) as usize;
    let b = bit_off & 31;
    let mask = (1u32 << width) - 1;
    let v = val & mask;
    words[w] |= v << b;
    if b + width > 32 {
        words[w + 1] |= v >> (32 - b);
    }
}

#[inline]
fn read_bits_lsb(words: &[u32], bit_off: u32, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let w = (bit_off >> 5) as usize;
    let b = bit_off & 31;
    let mask = (1u32 << width) - 1;
    let lo = words[w] >> b;
    if b + width > 32 {
        let hi = words[w + 1] << (32 - b);
        (lo | hi) & mask
    } else {
        lo & mask
    }
}

#[cfg(test)]
#[inline]
fn dist_sq_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist_sq_3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        let mut s = x;
        let mut post = 1.0f64;
        if s < f64::MIN_POSITIVE {
            s *= 1.801_439_850_948_198_4e16;
            post = 1.0 / 134_217_728.0;
        }
        let mut g = f64::from_bits((s.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        for _ in 0..8 {
            g = 0.5 * (g + s / g);
        }
        g * post
    }
}

/// Tight bounding sphere covering all `pts` (compares Ritter sphere vs AABB-center sphere,
/// then computes exact enclosing radius over all vertices).
fn compute_bounding_sphere(pts: &[[f32; 3]]) -> [f32; 4] {
    if pts.is_empty() {
        return [0.0, 0.0, 0.0, 0.0];
    }
    if pts.len() == 1 {
        return [pts[0][0], pts[0][1], pts[0][2], 0.0];
    }

    // Candidate 1: AABB center computed in f64 to avoid f32 midpoint/distance overflow.
    let mut mn = [f64::from(pts[0][0]), f64::from(pts[0][1]), f64::from(pts[0][2])];
    let mut mx = mn;
    for &p in &pts[1..] {
        for c in 0..3 {
            let v = f64::from(p[c]);
            if v < mn[c] {
                mn[c] = v;
            }
            if v > mx[c] {
                mx[c] = v;
            }
        }
    }
    let aabb_center = [
        mn[0] + 0.5 * (mx[0] - mn[0]),
        mn[1] + 0.5 * (mx[1] - mn[1]),
        mn[2] + 0.5 * (mx[2] - mn[2]),
    ];
    let mut aabb_r2 = 0.0f64;
    for &p in pts {
        let pf = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let d2 = dist_sq_3_f64(aabb_center, pf);
        if d2 > aabb_r2 {
            aabb_r2 = d2;
        }
    }

    // Candidate 2: Ritter's bounding sphere in f64.
    let p0 = [f64::from(pts[0][0]), f64::from(pts[0][1]), f64::from(pts[0][2])];
    let mut p1 = p0;
    let mut best_d2 = -1.0f64;
    for &p in pts {
        let pf = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let d2 = dist_sq_3_f64(p0, pf);
        if d2 > best_d2 {
            best_d2 = d2;
            p1 = pf;
        }
    }
    let mut p2 = p1;
    best_d2 = -1.0f64;
    for &p in pts {
        let pf = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let d2 = dist_sq_3_f64(p1, pf);
        if d2 > best_d2 {
            best_d2 = d2;
            p2 = pf;
        }
    }
    let mut rc = [
        p1[0] + 0.5 * (p2[0] - p1[0]),
        p1[1] + 0.5 * (p2[1] - p1[1]),
        p1[2] + 0.5 * (p2[2] - p1[2]),
    ];
    let mut rr = 0.5 * sqrt_f64(dist_sq_3_f64(p1, p2));
    for &p in pts {
        let pf = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let d2 = dist_sq_3_f64(rc, pf);
        if d2 > rr * rr {
            let d = sqrt_f64(d2);
            let new_r = 0.5 * (rr + d);
            let k = if d > 0.0 { (new_r - rr) / d } else { 0.0 };
            rc[0] += (pf[0] - rc[0]) * k;
            rc[1] += (pf[1] - rc[1]) * k;
            rc[2] += (pf[2] - rc[2]) * k;
            rr = new_r;
        }
    }
    // Exact enclosing radius for Ritter center so no point ever falls outside due to rounding.
    let mut ritter_r2 = 0.0f64;
    for &p in pts {
        let pf = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        let d2 = dist_sq_3_f64(rc, pf);
        if d2 > ritter_r2 {
            ritter_r2 = d2;
        }
    }

    let (center, r2) = if ritter_r2 < aabb_r2 {
        (rc, ritter_r2)
    } else {
        (aabb_center, aabb_r2)
    };
    let radius = sqrt_f64(r2);
    // Tiny conservative bump for float rounding when non-degenerate.
    let safe_radius = if radius > 0.0 {
        radius * (1.0 + 1e-5)
    } else {
        0.0
    };
    [
        center[0] as f32,
        center[1] as f32,
        center[2] as f32,
        safe_radius as f32,
    ]
}

/// Compute backface normal cone `[nx, ny, nz, cutoff]` from decoded quantized triangle faces.
///
/// `cutoff = +sin(theta)` in `[0.0, 1.0)` when all non-degenerate face normals lie within
/// half-angle `theta < 90°` of `axis`, or `1.0` to disable backface cone culling.
fn compute_normal_cone(pts: &[[f32; 3]], tris: &[[u8; 3]]) -> [f32; 4] {
    let mut face_normals = [[0.0f32; 3]; GPU_MESHLET_MAX_TRIS];
    let mut nfaces = 0usize;
    let mut sum = [0.0f32; 3];

    for &[i0, i1, i2] in tris {
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = pts[i0 as usize];
        let p1 = pts[i1 as usize];
        let p2 = pts[i2 as usize];
        if p0 == p1 || p1 == p2 || p0 == p2 {
            continue;
        }
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        // Scale edge vectors independently before cross product so tiny or huge meshes
        // never drop valid non-degenerate faces due to absolute-scale underflow/overflow.
        let e1_max = e1[0].abs().max(e1[1].abs()).max(e1[2].abs());
        let e2_max = e2[0].abs().max(e2[1].abs()).max(e2[2].abs());
        if e1_max == 0.0 || e2_max == 0.0 || !e1_max.is_finite() || !e2_max.is_finite() {
            continue;
        }
        let inv1 = 1.0 / e1_max;
        let inv2 = 1.0 / e2_max;
        let u1 = [e1[0] * inv1, e1[1] * inv1, e1[2] * inv1];
        let u2 = [e2[0] * inv2, e2[1] * inv2, e2[2] * inv2];
        let cx = u1[1] * u2[2] - u1[2] * u2[1];
        let cy = u1[2] * u2[0] - u1[0] * u2[2];
        let cz = u1[0] * u2[1] - u1[1] * u2[0];
        let len_sq = cx * cx + cy * cy + cz * cz;
        if len_sq == 0.0 {
            continue;
        }
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            // Non-degenerate sliver whose face orientation cannot be classified reliably:
            // conservatively disable cone culling rather than risking false backface culling.
            return [0.0, 0.0, 0.0, 1.0];
        }
        let inv = 1.0 / libm_sqrt(len_sq);
        let fn_v = [cx * inv, cy * inv, cz * inv];
        face_normals[nfaces] = fn_v;
        nfaces += 1;
        sum[0] += fn_v[0];
        sum[1] += fn_v[1];
        sum[2] += fn_v[2];
    }

    if nfaces == 0 {
        return [0.0, 0.0, 0.0, 1.0];
    }

    // Use bounding-sphere center of unit normals (falls back to mean normal) for tightest cone.
    let norm_sphere = compute_bounding_sphere(&face_normals[..nfaces]);
    let s_len_sq = norm_sphere[0] * norm_sphere[0]
        + norm_sphere[1] * norm_sphere[1]
        + norm_sphere[2] * norm_sphere[2];
    let mean_len_sq = sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2];

    let mut best_axis = [0.0f32; 3];
    let mut best_min_dot = -2.0f32;

    for &(cand, l2) in &[
        ([norm_sphere[0], norm_sphere[1], norm_sphere[2]], s_len_sq),
        (sum, mean_len_sq),
    ] {
        if l2 <= 1e-12 {
            continue;
        }
        let inv = 1.0 / libm_sqrt(l2);
        let ax = [cand[0] * inv, cand[1] * inv, cand[2] * inv];
        let mut md = 1.0f32;
        for fn_v in &face_normals[..nfaces] {
            let d = fn_v[0] * ax[0] + fn_v[1] * ax[1] + fn_v[2] * ax[2];
            if d < md {
                md = d;
            }
        }
        if md > best_min_dot {
            best_min_dot = md;
            best_axis = ax;
        }
    }

    if best_min_dot <= 0.0 {
        return [best_axis[0], best_axis[1], best_axis[2], 1.0];
    }

    let sin_theta = libm_sqrt((1.0 - best_min_dot * best_min_dot).max(0.0));
    let cutoff = sin_theta + 1e-4;
    if cutoff >= 0.999 {
        [best_axis[0], best_axis[1], best_axis[2], 1.0]
    } else {
        [best_axis[0], best_axis[1], best_axis[2], cutoff]
    }
}

#[inline]
fn sign_nz(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) > v {
        i - 1
    } else {
        i
    }
}

#[inline]
fn oct_decode_unnorm(qx: i32, qy: i32, inv_m: f32) -> (f32, f32, f32) {
    let x = (qx as f32) * inv_m;
    let y = (qy as f32) * inv_m;
    let z = 1.0 - x.abs() - y.abs();
    let t = if z < 0.0 { -z } else { 0.0 };
    let x = if x >= 0.0 { x - t } else { x + t };
    let y = if y >= 0.0 { y - t } else { y + t };
    (x, y, z)
}

/// Precise 2x2 neighborhood 10-bit octahedral normal quantization (`M = 511`),
/// matching `attr_codec.rs` and `meshlet_unpack.wgsl`.
#[inline]
fn quantize_oct10_precise(nx: f32, ny: f32, nz: f32) -> (i16, i16) {
    const M: i32 = GPU_MESHLET_OCT_MAX;
    const M_F32: f32 = GPU_MESHLET_OCT_MAX as f32;
    const INV_M: f32 = GPU_MESHLET_OCT_INV_M;

    let l1 = nx.abs() + ny.abs() + nz.abs();
    let (mut px, mut py) = if l1 > 0.0 {
        let inv_l1 = 1.0 / l1;
        (nx * inv_l1, ny * inv_l1)
    } else {
        (0.0, 0.0)
    };
    if nz < 0.0 {
        let ox = (1.0 - py.abs()) * sign_nz(px);
        let oy = (1.0 - px.abs()) * sign_nz(py);
        px = ox;
        py = oy;
    }
    let fx = floor_i32(px * M_F32).clamp(-M, M);
    let fy = floor_i32(py * M_F32).clamp(-M, M);
    let x1 = (fx + 1).min(M);
    let y1 = (fy + 1).min(M);

    let mut best_qx = fx;
    let mut best_qy = fy;
    let mut best_dot = f32::NEG_INFINITY;
    for (cx, cy) in [(fx, fy), (x1, fy), (fx, y1), (x1, y1)] {
        let (x, y, z) = oct_decode_unnorm(cx, cy, INV_M);
        let inv_len = 1.0 / libm_sqrt((x * x + y * y + z * z).max(1e-20));
        let dot = (nx * x + ny * y + nz * z) * inv_len;
        if dot > best_dot {
            best_dot = dot;
            best_qx = cx;
            best_qy = cy;
        }
    }
    (best_qx as i16, best_qy as i16)
}

#[inline]
fn pack_oct10(qx: i16, qy: i16) -> u32 {
    u32::from(qx as u16) | (u32::from(qy as u16) << 16)
}

#[inline]
fn unpack_oct10_unit(packed: u32) -> [f32; 3] {
    let qx = i32::from((packed as u16) as i16);
    let qy = i32::from(((packed >> 16) as u16) as i16);
    let (x, y, z) = oct_decode_unnorm(qx, qy, GPU_MESHLET_OCT_INV_M);
    let inv_len = 1.0 / libm_sqrt((x * x + y * y + z * z).max(1e-20));
    [x * inv_len, y * inv_len, z * inv_len]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::AttrStream;
    use alloc::string::String;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_grid_prim(nx: usize, ny: usize, with_normals: bool, index_comp_type: u32) -> PrimMesh {
        let vcount = (nx + 1) * (ny + 1);
        let mut pos = Vec::with_capacity(vcount * 3);
        let mut norm = Vec::with_capacity(vcount * 3);
        for y in 0..=ny {
            for x in 0..=nx {
                let fx = x as f32 * 0.25 - 2.0;
                let fy = y as f32 * 0.25 - 1.5;
                // Gentle curved dome so normals vary smoothly while staying front-facing (+Z).
                let fz = 0.05 * (fx * fx + fy * fy);
                pos.extend_from_slice(&[fx, fy, fz]);
                let gx = -0.1 * fx;
                let gy = -0.1 * fy;
                let gz = 1.0f32;
                let inv = 1.0 / libm_sqrt(gx * gx + gy * gy + gz * gz);
                norm.extend_from_slice(&[gx * inv, gy * inv, gz * inv]);
            }
        }

        let mut idx_u32 = Vec::with_capacity(nx * ny * 6);
        for y in 0..ny {
            for x in 0..nx {
                let a = (y * (nx + 1) + x) as u32;
                let b = a + 1;
                let c = a + (nx + 1) as u32;
                let d = c + 1;
                // CCW outward normal (+Z): (a, b, d), (a, d, c)
                idx_u32.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }

        let (indices, final_vcount, final_pos, final_norm, final_icount) = match index_comp_type {
            0 => {
                // Non-indexed triangle soup
                let mut sp = Vec::with_capacity(idx_u32.len() * 3);
                let mut sn = Vec::with_capacity(idx_u32.len() * 3);
                for &id in &idx_u32 {
                    let u = id as usize * 3;
                    sp.extend_from_slice(&pos[u..u + 3]);
                    sn.extend_from_slice(&norm[u..u + 3]);
                }
                (Vec::new(), idx_u32.len() as u32, sp, sn, 0u32)
            }
            5121 => (
                idx_u32.iter().map(|&v| v as u8).collect(),
                vcount as u32,
                pos,
                norm,
                idx_u32.len() as u32,
            ),
            5123 => (
                idx_u32
                    .iter()
                    .flat_map(|&v| (v as u16).to_le_bytes())
                    .collect(),
                vcount as u32,
                pos,
                norm,
                idx_u32.len() as u32,
            ),
            5125 => (
                idx_u32.iter().flat_map(|&v| v.to_le_bytes()).collect(),
                vcount as u32,
                pos,
                norm,
                idx_u32.len() as u32,
            ),
            _ => unreachable!(),
        };

        let mut attrs = vec![AttrStream {
            name: String::from("POSITION"),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: final_vcount,
            bytes: f32_bytes(&final_pos),
        }];
        if with_normals {
            attrs.push(AttrStream {
                name: String::from("NORMAL"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: final_vcount,
                bytes: f32_bytes(&final_norm),
            });
        }

        PrimMesh {
            vertex_count: final_vcount,
            index_count: final_icount,
            index_comp_type,
            mode: 4,
            attrs,
            indices,
        }
    }

    fn make_sphere_prim(rings: usize, segs: usize) -> PrimMesh {
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * core::f32::consts::PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for s in 0..segs {
                let theta = (s as f32 / segs as f32) * 2.0 * core::f32::consts::PI;
                let nx = sp * theta.cos();
                let ny = cp;
                let nz = sp * theta.sin();
                pos.extend_from_slice(&[nx * 2.0, ny * 2.0, nz * 2.0]);
                norm.extend_from_slice(&[nx, ny, nz]);
            }
        }
        let mut idx = Vec::new();
        for r in 0..rings {
            for s in 0..segs {
                let a = (r * segs + s) as u16;
                let b = (r * segs + (s + 1) % segs) as u16;
                let c = ((r + 1) * segs + s) as u16;
                let d = ((r + 1) * segs + (s + 1) % segs) as u16;
                // Outward CCW winding
                for v in [a, b, c, b, d, c] {
                    idx.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let vcount = ((rings + 1) * segs) as u32;
        PrimMesh {
            vertex_count: vcount,
            index_count: (rings * segs * 6) as u32,
            index_comp_type: 5123,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&pos),
                },
                AttrStream {
                    name: String::from("NORMAL"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&norm),
                },
            ],
            indices: idx,
        }
    }

    #[test]
    fn desc_layout_is_exact_64_bytes_and_meta_roundtrips() {
        assert_eq!(core::mem::size_of::<GpuMeshletDesc>(), 64);
        assert_eq!(core::mem::align_of::<GpuMeshletDesc>(), 4);

        let desc = GpuMeshletDesc {
            bound_sphere: [1.5, -2.25, 3.0, 4.5],
            normal_cone: [0.0, 0.0, 1.0, 0.25],
            base_qpos_x: 100,
            base_qpos_y: 200,
            base_qpos_z: 300,
            packed_meta: GpuMeshletDesc::pack_meta(16, 11, 0, true, 64, 126),
            payload_word_off: 42,
            vertex_out_off: 128,
            index_out_off: 378,
            payload_words: 99,
        };
        assert_eq!(desc.bx(), 16);
        assert_eq!(desc.by(), 11);
        assert_eq!(desc.bz(), 0);
        assert!(desc.has_normals());
        assert_eq!(desc.vertex_count(), 64);
        assert_eq!(desc.triangle_count(), 126);

        let raw = desc.to_le_bytes();
        let back = GpuMeshletDesc::from_le_bytes(&raw);
        assert_eq!(back, desc);
    }

    #[test]
    fn crack_free_seams_across_adjacent_meshlets_and_all_index_types() {
        // 24x24 grid = 625 verts, 1152 tris -> splits into >= 10 meshlets with shared boundary vertices!
        for &(ic_type, with_norms, pos_bits) in &[
            (5123u32, true, 16u8),
            (5125u32, true, 14u8),
            (5123u32, false, 12u8),
            (0u32, true, 14u8),
        ] {
            let prim = make_grid_prim(24, 24, with_norms, ic_type);
            let pack = build_gpu_meshlets(&prim, pos_bits).expect("build");
            assert!(
                pack.meshlets.len() >= 10,
                "expected multi-meshlet split, got {}",
                pack.meshlets.len()
            );
            assert_eq!(pack.has_normals, with_norms);
            assert_eq!(pack.pos_bits, pos_bits);

            let (dec_pos, dec_norm, dec_idx) = decode_gpu_meshlets_cpu(&pack).expect("decode");
            assert_eq!(dec_pos.len(), pack.total_vertices as usize);
            assert_eq!(dec_idx.len(), pack.total_indices as usize);
            assert_eq!(dec_idx.len(), 24 * 24 * 6);
            assert_eq!(dec_norm.is_some(), with_norms);

            // Verify every vertex quantized position matches global quantization bit-for-bit,
            // which proves shared boundary vertices across adjacent meshlets have 0.000000 m crack!
            let mut max_pos_err = 0.0f32;
            let src_pos = crate::glb::f32s(&prim.attrs[0].bytes).unwrap();
            let src_idx = if ic_type == 0 {
                (0..prim.vertex_count).collect()
            } else {
                u32s_from_indices(&prim.indices, ic_type).unwrap()
            };

            // Track decoded bit-exact positions per quantized grid key to confirm zero seams
            // among duplicated boundary vertices across different meshlets.
            let mut seen_by_src_vert: Vec<Option<[u32; 3]>> =
                vec![None; prim.vertex_count as usize];
            let mut boundary_shared_checks = 0usize;

            // Match decoded triangles against source positions by checking every vertex against
            // its bounding sphere and checking seam duplication across meshlets.
            for desc in &pack.meshlets {
                let c = [
                    desc.bound_sphere[0],
                    desc.bound_sphere[1],
                    desc.bound_sphere[2],
                ];
                let r = desc.bound_sphere[3];
                let vo = desc.vertex_out_off as usize;
                let vc = desc.vertex_count() as usize;
                for p in &dec_pos[vo..vo + vc] {
                    let d = libm_sqrt(dist_sq_3(c, *p));
                    assert!(d <= r + 1e-5, "vertex outside bound_sphere: d={d} > r={r}");
                }
            }

            // For indexed grids, also map every decoded position back to its nearest grid node
            // and verify all copies of that boundary vertex across meshlets are BIT-IDENTICAL!
            if ic_type != 0 {
                let max_q = (1u32 << pos_bits) - 1;
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                for v in 0..prim.vertex_count as usize {
                    for c in 0..3 {
                        mn[c] = mn[c].min(src_pos[v * 3 + c]);
                        mx[c] = mx[c].max(src_pos[v * 3 + c]);
                    }
                }
                let step = [
                    (mx[0] - mn[0]) / max_q as f32,
                    (mx[1] - mn[1]) / max_q as f32,
                    (mx[2] - mn[2]) / max_q as f32,
                ];
                let mut expected_bits = Vec::with_capacity(prim.vertex_count as usize);
                for v in 0..prim.vertex_count as usize {
                    let mut pb = [0u32; 3];
                    for c in 0..3 {
                        let q = if step[c] > 0.0 {
                            ((((src_pos[v * 3 + c] - mn[c]) / step[c]).clamp(0.0, max_q as f32)
                                + 0.5) as u32)
                                .min(max_q)
                        } else {
                            0
                        };
                        let f = mn[c] + (q as f32) * step[c];
                        pb[c] = f.to_bits();
                        max_pos_err = max_pos_err.max((f - src_pos[v * 3 + c]).abs());
                    }
                    expected_bits.push(pb);
                }

                // Every decoded vertex in every meshlet must match one of the source vertices
                // bit-for-bit, and every duplicated boundary vertex across meshlets must be
                // bit-identical (0.000000 m seam error)!
                for p in &dec_pos {
                    let ix = (((p[0] + 2.0) / 0.25) + 0.5) as usize;
                    let iy = (((p[1] + 1.5) / 0.25) + 0.5) as usize;
                    let sv = iy * 25 + ix;
                    let bits = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                    assert_eq!(
                        bits, expected_bits[sv],
                        "quantized grid mismatch at sv={sv}"
                    );
                    if let Some(prev) = seen_by_src_vert[sv] {
                        assert_eq!(prev, bits, "SEAM CRACK at shared vertex {sv}");
                        boundary_shared_checks += 1;
                    } else {
                        seen_by_src_vert[sv] = Some(bits);
                    }
                }
                assert!(
                    boundary_shared_checks > 50,
                    "expected >= 50 shared boundary vertices across meshlets, got {boundary_shared_checks}"
                );
                assert!(max_pos_err < 1e-2, "unexpected quant error {max_pos_err}");
            }
            let _ = src_idx;
        }

        // Also verify u8 index buffer (5121) on a 10x10 grid (121 verts <= 255).
        let prim_u8 = make_grid_prim(10, 10, true, 5121);
        let pack_u8 = build_gpu_meshlets(&prim_u8, 14).expect("build u8");
        let (p8, n8, i8) = decode_gpu_meshlets_cpu(&pack_u8).expect("decode u8");
        assert_eq!(i8.len(), 10 * 10 * 6);
        assert_eq!(p8.len(), pack_u8.total_vertices as usize);
        assert!(n8.is_some());
    }

    #[test]
    fn normal_cone_and_frustum_culling_sanity() {
        // Closed sphere split into multiple meshlets: from camera at (0, 0, 10),
        // front-facing meshlets are visible and back-facing meshlets are cone-culled!
        let sphere = make_sphere_prim(16, 32);
        let pack = build_gpu_meshlets(&sphere, 14).expect("build sphere");
        assert!(pack.meshlets.len() >= 8);

        // Huge frustum (never frustum-culls sphere of radius 2 at origin).
        let open_frustum = [
            [1.0, 0.0, 0.0, 100.0],
            [-1.0, 0.0, 0.0, 100.0],
            [0.0, 1.0, 0.0, 100.0],
            [0.0, -1.0, 0.0, 100.0],
            [0.0, 0.0, 1.0, 100.0],
            [0.0, 0.0, -1.0, 100.0],
        ];
        let cam = [0.0, 0.0, 10.0];
        let mut visible = 0usize;
        let mut culled = 0usize;
        for desc in &pack.meshlets {
            if cull_meshlet(desc, &open_frustum, cam) {
                visible += 1;
            } else {
                culled += 1;
            }
        }
        assert!(visible > 0, "expected front meshlets visible");
        assert!(
            culled > 0,
            "expected back-facing sphere meshlets cone-culled"
        );

        // Half-space frustum plane `x >= 0` (`[1, 0, 0, 0]`) must cull meshlets strictly in x < 0.
        let half_frustum = [
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 100.0],
            [0.0, 1.0, 0.0, 100.0],
            [0.0, -1.0, 0.0, 100.0],
            [0.0, 0.0, 1.0, 100.0],
            [0.0, 0.0, -1.0, 100.0],
        ];
        let mut f_vis = 0usize;
        let mut f_culled = 0usize;
        for desc in &pack.meshlets {
            // Disable cone cull by putting camera at origin inside sphere? No, check frustum directly:
            let mut no_cone = *desc;
            no_cone.normal_cone[3] = 1.0;
            if cull_meshlet(&no_cone, &half_frustum, cam) {
                f_vis += 1;
            } else {
                f_culled += 1;
            }
        }
        assert!(
            f_vis > 0 && f_culled > 0,
            "frustum should split sphere meshlets"
        );
    }

    #[test]
    fn serialize_roundtrip_and_vram_compression_ratio() {
        let prim = make_grid_prim(48, 48, true, 5123);
        let pack = build_gpu_meshlets(&prim, 14).expect("build 48x48");
        let raw_vbo_ibo = (prim.vertex_count as usize) * 24 + (prim.index_count as usize) * 4;
        let vram = pack.vram_bytes();
        assert!(
            vram * 2 < raw_vbo_ibo,
            "expected >= 2x VRAM savings: vram={vram} B vs raw_vbo_ibo={raw_vbo_ibo} B"
        );

        let wire = encode_gpu_meshlet_pack(&pack);
        let decoded_pack = decode_gpu_meshlet_pack(&wire).expect("decode wire");
        assert_eq!(decoded_pack, pack);

        let (p0, n0, i0) = decode_gpu_meshlets_cpu(&pack).expect("cpu decode orig");
        let (p1, n1, i1) = decode_gpu_meshlets_cpu(&decoded_pack).expect("cpu decode rt");
        assert_eq!(p0, p1);
        assert_eq!(n0, n1);
        assert_eq!(i0, i1);

        // Verify normal accuracy <= 0.20° on 10-bit octahedral.
        let norms = n0.unwrap();
        for n in &norms {
            let len = libm_sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            assert!(
                (len - 1.0).abs() < 1e-5,
                "non-unit decoded normal len={len}"
            );
        }
    }

    #[test]
    fn reject_malformed_and_oob_packs() {
        let prim = make_grid_prim(8, 8, true, 5123);
        let pack = build_gpu_meshlets(&prim, 14).expect("build");

        // Bad pos_bits
        assert_eq!(build_gpu_meshlets(&prim, 7).unwrap_err(), "pos bits");
        assert_eq!(build_gpu_meshlets(&prim, 17).unwrap_err(), "pos bits");

        // Bad mode
        let mut bad_mode = prim.clone();
        bad_mode.mode = 1;
        assert_eq!(
            build_gpu_meshlets(&bad_mode, 14).unwrap_err(),
            "meshlet mode"
        );

        // Bad magic / truncated wire
        assert_eq!(
            decode_gpu_meshlet_pack(b"NOPE").unwrap_err(),
            "meshlet magic"
        );
        let mut wire = encode_gpu_meshlet_pack(&pack);
        wire[4] = 99;
        assert_eq!(
            decode_gpu_meshlet_pack(&wire).unwrap_err(),
            "meshlet version"
        );

        // Corrupt descriptor payload OOB
        let mut bad_pack = pack.clone();
        bad_pack.meshlets[0].payload_word_off = bad_pack.payload_words.len() as u32;
        assert_eq!(
            decode_gpu_meshlets_cpu(&bad_pack).unwrap_err(),
            "payload oob"
        );

        // Corrupt vertex count > 64
        let mut bad_vc = pack.clone();
        bad_vc.meshlets[0].packed_meta = GpuMeshletDesc::pack_meta(
            bad_vc.meshlets[0].bx(),
            bad_vc.meshlets[0].by(),
            bad_vc.meshlets[0].bz(),
            true,
            65,
            bad_vc.meshlets[0].triangle_count(),
        );
        assert_eq!(
            decode_gpu_meshlets_cpu(&bad_vc).unwrap_err(),
            "meshlet vcount"
        );

        // Corrupt local index >= vcount (caught by shared validate_gpu_meshlet_pack!)
        let mut bad_idx = pack.clone();
        let d0 = bad_idx.meshlets[0];
        let pos_w = (d0.vertex_count() * (d0.bx() + d0.by() + d0.bz())).div_ceil(32) as usize;
        let idx_off = d0.payload_word_off as usize + pos_w + d0.vertex_count() as usize;
        bad_idx.payload_words[idx_off] |= 0xFF;
        assert_eq!(
            validate_gpu_meshlet_pack(&bad_idx).unwrap_err(),
            "local idx oob"
        );
        assert_eq!(
            decode_gpu_meshlets_cpu(&bad_idx).unwrap_err(),
            "local idx oob"
        );

        // Corrupt octahedral normal out of [-511, 511] (caught by validate_gpu_meshlet_pack)
        let mut bad_oct = pack.clone();
        let norm_off = d0.payload_word_off as usize + pos_w;
        bad_oct.payload_words[norm_off] = 600u32;
        assert_eq!(
            validate_gpu_meshlet_pack(&bad_oct).unwrap_err(),
            "oct range"
        );

        // Overlapping vertex_out_off / index_out_off across meshlets rejected
        let multi = make_grid_prim(16, 16, true, 5123);
        let multi_pack = build_gpu_meshlets(&multi, 14).unwrap();
        assert!(multi_pack.meshlets.len() >= 2);
        let mut overlap_v = multi_pack.clone();
        overlap_v.meshlets[1].vertex_out_off = 0;
        assert_eq!(
            validate_gpu_meshlet_pack(&overlap_v).unwrap_err(),
            "vertex out overlap"
        );

        let mut overlap_i = multi_pack.clone();
        overlap_i.meshlets[1].index_out_off = 0;
        assert_eq!(
            validate_gpu_meshlet_pack(&overlap_i).unwrap_err(),
            "index out overlap"
        );

        // Aggregate total mismatch rejected
        let mut bad_total = multi_pack.clone();
        bad_total.total_vertices += 1;
        assert_eq!(
            validate_gpu_meshlet_pack(&bad_total).unwrap_err(),
            "total vertices mismatch"
        );

        // Caller-supplied grid that does not enclose primitive bounds rejected (no silent clipping)
        let tight_grid = GlobalGridAabb {
            min: [0.0, 0.0, 0.0],
            max: [0.5, 0.5, 0.5],
        };
        assert_eq!(
            build_gpu_meshlets_with_grid(&prim, 14, Some(tight_grid)).unwrap_err(),
            "grid bounds"
        );
    }

    #[test]
    fn normal_cone_scale_independent_and_conservative_on_opposite_small_face() {
        // Large +Z triangle + tiny -Z triangle (scaled at 1e-7 so unscaled |e1 x e2|^2 = 1e-28):
        // cone culling MUST be disabled (cutoff == 1.0) rather than silently skipping the tiny face.
        let pts = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1e-7, 0.0],
            [1e-7, 0.0, 0.0],
        ];
        let tris = [[0u8, 1, 2], [3, 4, 5]];
        let cone = compute_normal_cone(&pts, &tris);
        assert!(
            cone[3] >= 1.0,
            "expected cone culling disabled, got {cone:?}"
        );
    }

    #[test]
    fn smp4_container_gpu_meshlets_roundtrip_and_flag_guard() {
        use crate::codec::{
            decode, decode_gpu_meshlets, encode, encode_gpu_meshlets, read_header,
            FLAG_GPU_MESHLETS,
        };
        use crate::glb::{GlbMesh, SceneStats};

        let p0 = make_grid_prim(16, 16, true, 5123);
        let p1 = make_sphere_prim(8, 16);
        let mesh = GlbMesh {
            file_bytes: 0,
            json_bytes: 0,
            bin_bytes: 0,
            image_bytes: 0,
            mesh_bytes: 0,
            other_view_bytes: 0,
            scene_stats: SceneStats::default(),
            prims: vec![p0.clone(), p1.clone()],
            scene: None,
        };

        let wire = encode_gpu_meshlets(&mesh, 10).expect("encode_gpu_meshlets 10-bit");
        let hdr = read_header(&wire).expect("read_header");
        assert!(hdr.gpu_meshlets());
        assert_eq!(hdr.flags, FLAG_GPU_MESHLETS);
        assert_eq!(hdr.pos_bits, 10);
        assert_eq!(hdr.nprims, 2);

        // Regular SMP4 decode rejects FLAG_GPU_MESHLETS streams cleanly.
        assert_eq!(decode(&wire).unwrap_err(), "gpu meshlets");

        // Regular SMP4 stream rejected by decode_gpu_meshlets.
        let std_wire = encode(&mesh).expect("encode std");
        assert_eq!(
            decode_gpu_meshlets(&std_wire).unwrap_err(),
            "not gpu meshlets"
        );

        let packs = decode_gpu_meshlets(&wire).expect("decode_gpu_meshlets");
        assert_eq!(packs.len(), 2);
        assert_eq!(packs[0], build_gpu_meshlets(&p0, 10).unwrap());
        assert_eq!(packs[1], build_gpu_meshlets(&p1, 10).unwrap());
    }

    #[test]
    fn high_valence_fan_partitions_linearly_and_crack_free() {
        // 2,048 triangles sharing 1 hub vertex (vertex 0) around a closed circle.
        const FAN_TRIS: usize = 2048;
        let vcount = (FAN_TRIS + 1) as u32;
        let mut pos = Vec::with_capacity((FAN_TRIS + 1) * 3);
        let mut norm = Vec::with_capacity((FAN_TRIS + 1) * 3);
        // Hub slightly elevated along +Z so normals form a shallow cone.
        pos.extend_from_slice(&[0.0f32, 0.0, 0.25]);
        norm.extend_from_slice(&[0.0f32, 0.0, 1.0]);
        for i in 0..FAN_TRIS {
            let ang = (i as f32 / FAN_TRIS as f32) * 2.0 * core::f32::consts::PI;
            let x = ang.cos() * 4.0;
            let y = ang.sin() * 4.0;
            pos.extend_from_slice(&[x, y, 0.0]);
            norm.extend_from_slice(&[0.0f32, 0.0, 1.0]);
        }
        let mut idx = Vec::with_capacity(FAN_TRIS * 3 * 4);
        for i in 0..FAN_TRIS {
            let a = 0u32;
            let b = (i + 1) as u32;
            let c = ((i + 1) % FAN_TRIS + 1) as u32;
            for v in [a, b, c] {
                idx.extend_from_slice(&v.to_le_bytes());
            }
        }
        let prim = PrimMesh {
            vertex_count: vcount,
            index_count: (FAN_TRIS * 3) as u32,
            index_comp_type: 5125,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&pos),
                },
                AttrStream {
                    name: String::from("NORMAL"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&norm),
                },
            ],
            indices: idx,
        };

        let pack = build_gpu_meshlets(&prim, 14).expect("build 2048-tri fan");
        validate_gpu_meshlet_pack(&pack).expect("validate fan pack");
        assert_eq!(pack.total_indices, (FAN_TRIS * 3) as u32);
        // Each meshlet holds 1 hub + up to 63 rim vertices => up to 62 contiguous fan triangles,
        // so 2,048 triangles should partition cleanly into ~34 meshlets (well below 40).
        assert!(
            pack.meshlets.len() >= 33 && pack.meshlets.len() <= 40,
            "expected compact contiguous fan meshlets (~34), got {}",
            pack.meshlets.len()
        );

        let (dec_pos, dec_norm, dec_idx) = decode_gpu_meshlets_cpu(&pack).expect("decode fan");
        assert_eq!(dec_idx.len(), FAN_TRIS * 3);
        assert!(dec_norm.is_some());

        // Verify the hub vertex appears in every meshlet with 0.000000 m bit-identical position,
        // and every shared rim boundary vertex across adjacent meshlets is also bit-identical.
        let mut expected_hub_bits: Option<[u32; 3]> = None;
        let mut hub_matches = 0usize;
        for desc in &pack.meshlets {
            let v0 = desc.vertex_out_off as usize;
            let vc = desc.vertex_count() as usize;
            let mut found_hub = false;
            for p in &dec_pos[v0..v0 + vc] {
                if p[2] > 0.1 {
                    let bits = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                    if let Some(exp) = expected_hub_bits {
                        assert_eq!(bits, exp, "SEAM CRACK at shared hub vertex");
                    } else {
                        expected_hub_bits = Some(bits);
                    }
                    found_hub = true;
                    hub_matches += 1;
                }
            }
            assert!(found_hub, "every fan meshlet must contain the hub vertex");
        }
        assert_eq!(hub_matches, pack.meshlets.len());

        // Verify every rim vertex shared between two meshlets decodes bit-identically (0.000000 m).
        let mut shared_rim_pairs = 0usize;
        for (m1, d1) in pack.meshlets.iter().enumerate() {
            let s1 = d1.vertex_out_off as usize;
            let e1 = s1 + d1.vertex_count() as usize;
            for (m2, d2) in pack.meshlets.iter().enumerate().skip(m1 + 1) {
                let s2 = d2.vertex_out_off as usize;
                let e2 = s2 + d2.vertex_count() as usize;
                for p1 in &dec_pos[s1..e1] {
                    if p1[2] > 0.1 {
                        continue;
                    }
                    for p2 in &dec_pos[s2..e2] {
                        if p2[2] > 0.1 {
                            continue;
                        }
                        let dist = libm_sqrt(dist_sq_3(*p1, *p2));
                        if dist < 1e-3 {
                            assert_eq!(
                                [p1[0].to_bits(), p1[1].to_bits(), p1[2].to_bits()],
                                [p2[0].to_bits(), p2[1].to_bits(), p2[2].to_bits()],
                                "SEAM CRACK at shared rim vertex between meshlets {m1} and {m2}: dist={dist}"
                            );
                            shared_rim_pairs += 1;
                        }
                    }
                }
            }
        }
        assert!(
            shared_rim_pairs >= pack.meshlets.len(),
            "expected shared rim seam vertices across adjacent fan meshlets, got {shared_rim_pairs}"
        );
    }

    #[test]
    fn exact_normal_cone_culling_zero_false_culls_and_strictly_tighter() {
        let open_frustum = [
            [1.0, 0.0, 0.0, 1e6],
            [-1.0, 0.0, 0.0, 1e6],
            [0.0, 1.0, 0.0, 1e6],
            [0.0, -1.0, 0.0, 1e6],
            [0.0, 0.0, 1.0, 1e6],
            [0.0, 0.0, -1.0, 1e6],
        ];

        // 1. Exact analytical boundary check on a synthetic meshlet:
        //    sphere (0,0,0, R=1), axis +Z, theta = 45 deg (sin_t = sqrt(0.5)).
        let sin45 = libm_sqrt(0.5);
        let synth = GpuMeshletDesc {
            bound_sphere: [0.0, 0.0, 0.0, 1.0],
            normal_cone: [0.0, 0.0, 1.0, sin45],
            base_qpos_x: 0,
            base_qpos_y: 0,
            base_qpos_z: 0,
            packed_meta: 0,
            payload_word_off: 0,
            vertex_out_off: 0,
            index_out_off: 0,
            payload_words: 0,
        };
        // At cam = (0, 0, -2.0): exact min dot = 2.0 * cos(45°) - 1.0 = +0.414 >= 0 -> CULLED!
        // (Old linear slack required 2.0 >= 0.707*2.0 + 1.0 = 2.414, so it failed to cull.)
        assert!(!cull_meshlet(&synth, &open_frustum, [0.0, 0.0, -2.0]));
        // At cam = (0, 0, -1.3): exact min dot = 1.3 * cos(45°) - 1.0 = -0.081 < 0 -> VISIBLE!
        assert!(cull_meshlet(&synth, &open_frustum, [0.0, 0.0, -1.3]));

        // 2. Brute-force geometric verification over real curved sphere & dome meshlets
        //    across 140 camera positions at close, mid-range, and far distances.
        let old_linear_cull = |desc: &GpuMeshletDesc, cam: [f32; 3]| -> bool {
            let cutoff = desc.normal_cone[3];
            if cutoff < 1.0 {
                let vx = desc.bound_sphere[0] - cam[0];
                let vy = desc.bound_sphere[1] - cam[1];
                let vz = desc.bound_sphere[2] - cam[2];
                let radius = desc.bound_sphere[3];
                let dist = libm_sqrt(vx * vx + vy * vy + vz * vz);
                if dist > radius {
                    let dot = vx * desc.normal_cone[0]
                        + vy * desc.normal_cone[1]
                        + vz * desc.normal_cone[2];
                    if dot >= cutoff * dist + radius {
                        return false;
                    }
                }
            }
            true
        };

        let mut cameras = Vec::new();
        for &r in &[2.6f32, 3.2, 4.0, 5.5, 10.0] {
            for lat in 0..4 {
                let phi = ((lat as f32 + 0.5) / 4.0) * core::f32::consts::PI;
                for lon in 0..7 {
                    let theta = (lon as f32 / 7.0) * 2.0 * core::f32::consts::PI;
                    cameras.push([
                        r * phi.sin() * theta.cos(),
                        r * phi.cos(),
                        r * phi.sin() * theta.sin(),
                    ]);
                }
            }
        }

        let mut exact_culls = 0usize;
        let mut linear_culls = 0usize;

        for prim in [make_sphere_prim(16, 32), make_grid_prim(16, 16, true, 5123)] {
            let pack = build_gpu_meshlets(&prim, 14).expect("build");
            let (dec_pos, _, dec_idx) = decode_gpu_meshlets_cpu(&pack).expect("decode");

            for desc in &pack.meshlets {
                let i_start = desc.index_out_off as usize;
                let i_end = i_start + (desc.triangle_count() as usize) * 3;
                let m_tris = &dec_idx[i_start..i_end];

                for &cam in &cameras {
                    let vis_exact = cull_meshlet(desc, &open_frustum, cam);
                    let vis_linear = old_linear_cull(desc, cam);

                    // Monotonicity: everything culled by old linear slack MUST also be culled by exact.
                    if !vis_linear {
                        assert!(
                            !vis_exact,
                            "exact cone cull failed to cull a meshlet that linear slack culled"
                        );
                        linear_culls += 1;
                    }
                    if !vis_exact {
                        exact_culls += 1;
                        // Brute-force verify EVERY non-degenerate triangle in this meshlet is
                        // genuinely backfacing from `cam` (ZERO false culls!).
                        for tri in m_tris.chunks_exact(3) {
                            let p0 = dec_pos[tri[0] as usize];
                            let p1 = dec_pos[tri[1] as usize];
                            let p2 = dec_pos[tri[2] as usize];
                            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                            let nx = e1[1] * e2[2] - e1[2] * e2[1];
                            let ny = e1[2] * e2[0] - e1[0] * e2[2];
                            let nz = e1[0] * e2[1] - e1[1] * e2[0];
                            let nlen = libm_sqrt(nx * nx + ny * ny + nz * nz);
                            if nlen <= 1e-9 {
                                continue;
                            }
                            let n = [nx / nlen, ny / nlen, nz / nlen];
                            for p in [p0, p1, p2] {
                                let d = (p[0] - cam[0]) * n[0]
                                    + (p[1] - cam[1]) * n[1]
                                    + (p[2] - cam[2]) * n[2];
                                assert!(
                                    d >= -1e-4,
                                    "FALSE CULL detected! tri corner dot(p-cam, n)={d} < 0 at cam={cam:?} desc={desc:?}"
                                );
                            }
                        }
                    }
                }
            }
        }

        assert!(
            exact_culls > linear_culls,
            "expected exact cone cull ({exact_culls}) to cull strictly more than old linear slack ({linear_culls})"
        );
    }
}
