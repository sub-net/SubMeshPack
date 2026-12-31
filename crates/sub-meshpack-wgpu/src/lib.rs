//! Portable `wgpu` WGSL GPU compute vertex unpacker for SubMeshPack (`SMP4`).
//!
//! Executes Tier 1 hybrid GPU compute unpacking on top of the existing `SMP4` wire format
//! (zero wire break):
//! 1. CPU runs [`sub_meshpack_core::decode_quantized`] to finish entropy decoding and
//!    `PredPlan`/delta unwrapping into compact quantized planes (`Quant16Soa`, `OctNormal`,
//!    `PaletteF32`, `RawBytes`).
//! 2. GPU runs baseline WebGPU-portable WGSL compute kernels (`vertex_unpack.wgsl`,
//!    strictly validated with `naga::valid::Capabilities::empty()`, zero extensions,
//!    pure coalesced `u32` word loads, 256 threads/workgroup) directly into a caller's
//!    interleaved `VERTEX | STORAGE` `array<u32>` vertex buffer at configurable
//!    `(stride_bytes, offset_bytes)`.
//!
//! Use [`MeshUnpackPipeline`] together with a reusable [`MeshUnpackRing`] to unpack
//! primitives with zero per-call GPU buffer reallocations once capacity fits.

#![forbid(unsafe_code)]

pub mod meshlet;

use std::fmt;
use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_meshpack_core::glb::comp_type_size;
use sub_meshpack_core::{decode_quantized, QuantizedAttr, QuantizedAttrData, QuantizedPrim};

pub use meshlet::{
    cull_meshlet_with_config, DrawIndexedIndirectArgs, FrustumCullConfig, GpuMeshletBuffers,
    GpuMeshletPipeline, CULL_FLAG_CONE, CULL_FLAG_FLIP_WINDING, CULL_FLAG_FRUSTUM,
    CULL_FLAG_ORTHOGRAPHIC, MESHLET_UNPACK_WGSL, MESHLET_WORKGROUP_SIZE,
};

/// WGSL compute shader source containing `unpack_quant16`, `unpack_oct_normal`,
/// `unpack_palette_f32`, and `unpack_raw_words`.
pub const VERTEX_UNPACK_WGSL: &str = include_str!("shaders/vertex_unpack.wgsl");

/// All WGSL shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("vertex_unpack.wgsl", VERTEX_UNPACK_WGSL),
    ("meshlet_unpack.wgsl", MESHLET_UNPACK_WGSL),
];

/// Default number of ring slots used by [`MeshUnpackRing::new`] (double-buffered).
pub const DEFAULT_RING_SLOTS: usize = 2;

const WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const TIER1_STORAGE_BUFFERS_PER_STAGE: u32 = 3;
const INITIAL_SRC_WORDS: usize = 1024;
const INITIAL_PALETTE_FLOATS: usize = 256;
const INITIAL_DISPATCHES: usize = 16;

/// Error returned by `sub-meshpack-wgpu` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    /// Caller-supplied layout, primitive metadata, or destination buffer failed validation.
    InvalidInput(&'static str),
    /// Requested GPU allocation, binding, or compute dispatch exceeds `device.limits()`.
    LimitExceeded(&'static str),
    /// `SMP4` stream decoding failed inside `sub-meshpack-core`.
    Decode(&'static str),
    /// GPU staging buffer readback failed.
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid GPU vertex unpack input: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "GPU device limit exceeded: {msg}"),
            Self::Decode(msg) => write!(f, "SMP4 decode failed: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for WgpuError {}

/// Single 4-byte-aligned attribute slot inside an interleaved GPU vertex buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttrSlot {
    /// glTF attribute semantic name (e.g. `"POSITION"`, `"NORMAL"`, `"TEXCOORD_0"`, `"JOINTS_0"`).
    pub name: String,
    /// Byte offset from the start of each vertex record (must be a multiple of 4).
    pub offset_bytes: u32,
}

impl AttrSlot {
    /// Construct a new attribute slot at `offset_bytes`.
    pub fn new(name: impl Into<String>, offset_bytes: u32) -> Self {
        Self {
            name: name.into(),
            offset_bytes,
        }
    }
}

/// Interleaved 4-byte-aligned GPU vertex buffer layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexLayout {
    /// Total stride per vertex in bytes (must be non-zero and a multiple of 4).
    pub stride_bytes: u32,
    /// Attribute slots written by GPU unpack kernels.
    pub slots: Vec<AttrSlot>,
}

impl VertexLayout {
    /// Construct and validate a [`VertexLayout`].
    pub fn new(stride_bytes: u32, slots: Vec<AttrSlot>) -> Result<Self, WgpuError> {
        let layout = Self {
            stride_bytes,
            slots,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Validate 4-byte alignment, non-zero stride, non-empty unique attribute names,
    /// and in-bounds offsets.
    pub fn validate(&self) -> Result<(), WgpuError> {
        if self.stride_bytes == 0 || !self.stride_bytes.is_multiple_of(4) {
            return Err(WgpuError::InvalidInput(
                "vertex layout stride_bytes must be non-zero and 4-byte aligned",
            ));
        }
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.name.is_empty() {
                return Err(WgpuError::InvalidInput(
                    "vertex layout slot name must not be empty",
                ));
            }
            if !slot.offset_bytes.is_multiple_of(4) {
                return Err(WgpuError::InvalidInput(
                    "vertex layout slot offset_bytes must be 4-byte aligned",
                ));
            }
            if slot.offset_bytes >= self.stride_bytes {
                return Err(WgpuError::InvalidInput(
                    "vertex layout slot offset_bytes exceeds stride_bytes",
                ));
            }
            if self.slots[..i].iter().any(|prev| prev.name == slot.name) {
                return Err(WgpuError::InvalidInput(
                    "vertex layout contains duplicate attribute slot names",
                ));
            }
        }
        Ok(())
    }

    /// Look up an attribute slot by glTF semantic name.
    #[inline]
    pub fn slot(&self, name: &str) -> Option<&AttrSlot> {
        self.slots.iter().find(|s| s.name == name)
    }

    /// Build a tightly-packed 4-byte-aligned interleaved [`VertexLayout`] covering every
    /// attribute present on `prim` in primitive order.
    pub fn from_prim(prim: &QuantizedPrim) -> Result<Self, WgpuError> {
        if prim.attrs.is_empty() {
            return Err(WgpuError::InvalidInput(
                "cannot derive vertex layout from primitive with no attributes",
            ));
        }
        let mut slots = Vec::with_capacity(prim.attrs.len());
        let mut offset = 0u32;
        for attr in &prim.attrs {
            let bytes = attr_output_bytes(attr)?;
            slots.push(AttrSlot {
                name: attr.name.clone(),
                offset_bytes: offset,
            });
            offset = offset
                .checked_add(bytes)
                .ok_or(WgpuError::InvalidInput("vertex layout stride overflow"))?;
        }
        Self::new(offset, slots)
    }
}

/// GPU-resident vertex and optional index buffers produced by [`MeshUnpackPipeline::decode_smp_to_gpu`].
#[derive(Debug)]
pub struct GpuMeshBuffers {
    /// Interleaved GPU vertex buffer (`VERTEX | STORAGE | COPY_SRC`).
    pub vertex_buffer: wgpu::Buffer,
    /// Optional GPU index buffer (`INDEX | COPY_DST`), or `None` for non-indexed primitives.
    pub index_buffer: Option<wgpu::Buffer>,
    /// Number of vertices unpacked into `vertex_buffer`.
    pub vertex_count: u32,
    /// Number of indices uploaded into `index_buffer` (`0` when non-indexed).
    pub index_count: u32,
    /// WebGPU index format (`Uint16` or `Uint32`), or `None` for non-indexed primitives.
    /// Note: glTF `u8` (`5121`) indices are widened to `Uint16` since WebGPU has no `Uint8` index format.
    pub index_format: Option<wgpu::IndexFormat>,
}

/// Compute the 4-byte-aligned output byte width written per vertex for a [`QuantizedAttr`].
pub fn attr_output_bytes(attr: &QuantizedAttr) -> Result<u32, WgpuError> {
    if attr.ncomp == 0 || attr.ncomp > 4 {
        return Err(WgpuError::InvalidInput("attribute ncomp must be in 1..=4"));
    }
    let words = match &attr.data {
        QuantizedAttrData::Quant16Soa { .. } | QuantizedAttrData::PaletteF32 { .. } => {
            u32::from(attr.ncomp)
        }
        QuantizedAttrData::OctNormal { .. } => {
            if attr.ncomp != 3 {
                return Err(WgpuError::InvalidInput(
                    "OctNormal attribute must have ncomp == 3",
                ));
            }
            3
        }
        QuantizedAttrData::RawBytes(_) => {
            let csize = comp_type_size(attr.comp_type)
                .map_err(|_| WgpuError::InvalidInput("unsupported RawBytes component type"))?;
            let elem_bytes = csize
                .checked_mul(usize::from(attr.ncomp))
                .ok_or(WgpuError::InvalidInput("attribute byte width overflow"))?;
            elem_bytes.div_ceil(4) as u32
        }
    };
    words.checked_mul(4).ok_or(WgpuError::InvalidInput(
        "attribute output byte width overflow",
    ))
}

/// Pack `u16` values two-per-`u32` (little-endian: low 16 bits = `vals[2k]`,
/// high 16 bits = `vals[2k + 1]`, zero-padded if `vals.len()` is odd).
pub fn pack_u16_words(vals: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(vals.len().div_ceil(2));
    pack_u16_words_into(vals, &mut out);
    out
}

/// Append `u16` values packed two-per-`u32` into `out`.
pub fn pack_u16_words_into(vals: &[u16], out: &mut Vec<u32>) {
    out.reserve(vals.len().div_ceil(2));
    let chunks = vals.chunks_exact(2);
    let rem = chunks.remainder();
    for c in chunks {
        out.push(u32::from(c[0]) | (u32::from(c[1]) << 16));
    }
    if let Some(&last) = rem.first() {
        out.push(u32::from(last));
    }
}

/// Pack signed octahedral coordinate pairs `(qx[i], qy[i])` one pair per `u32`
/// (low 16 bits = `qx as u16`, high 16 bits = `qy as u16`).
pub fn pack_i16_pair_words(qx: &[i16], qy: &[i16]) -> Result<Vec<u32>, WgpuError> {
    let mut out = Vec::with_capacity(qx.len());
    pack_i16_pair_words_into(qx, qy, &mut out)?;
    Ok(out)
}

/// Append packed `(qx[i], qy[i])` pairs into `out`.
pub fn pack_i16_pair_words_into(
    qx: &[i16],
    qy: &[i16],
    out: &mut Vec<u32>,
) -> Result<(), WgpuError> {
    if qx.len() != qy.len() {
        return Err(WgpuError::InvalidInput(
            "OctNormal qx and qy slices must have equal length",
        ));
    }
    out.reserve(qx.len());
    for (&x, &y) in qx.iter().zip(qy.iter()) {
        out.push(u32::from(x as u16) | (u32::from(y as u16) << 16));
    }
    Ok(())
}

/// Pack raw per-vertex attribute bytes into `u32` words (`elem_bytes.div_ceil(4)` words
/// per vertex, zero-padding any trailing bytes of a non-4-byte-aligned vertex element).
/// Returns `(packed_words, words_per_vertex)`.
pub fn pack_raw_attr_words(
    bytes: &[u8],
    vertex_count: usize,
    elem_bytes: usize,
) -> Result<(Vec<u32>, u32), WgpuError> {
    let mut out = Vec::new();
    let wpv = pack_raw_attr_words_into(bytes, vertex_count, elem_bytes, &mut out)?;
    Ok((out, wpv))
}

/// Append raw per-vertex attribute bytes packed into `u32` words into `out`.
/// Returns `words_per_vertex`.
pub fn pack_raw_attr_words_into(
    bytes: &[u8],
    vertex_count: usize,
    elem_bytes: usize,
    out: &mut Vec<u32>,
) -> Result<u32, WgpuError> {
    if elem_bytes == 0 {
        return Err(WgpuError::InvalidInput(
            "raw attribute elem_bytes must be > 0",
        ));
    }
    let expected = vertex_count
        .checked_mul(elem_bytes)
        .ok_or(WgpuError::InvalidInput("raw attribute byte size overflow"))?;
    if bytes.len() != expected {
        return Err(WgpuError::InvalidInput(
            "raw attribute byte length does not match vertex_count * elem_bytes",
        ));
    }
    let wpv = elem_bytes.div_ceil(4);
    let total_words = vertex_count
        .checked_mul(wpv)
        .ok_or(WgpuError::InvalidInput("raw attribute word count overflow"))?;
    out.reserve(total_words);

    if elem_bytes.is_multiple_of(4) {
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    } else {
        for vert in bytes.chunks_exact(elem_bytes) {
            let mut full = vert.chunks_exact(4);
            for chunk in &mut full {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let rem = full.remainder();
            if !rem.is_empty() {
                let mut tail = [0u8; 4];
                tail[..rem.len()].copy_from_slice(rem);
                out.push(u32::from_le_bytes(tail));
            }
        }
    }
    u32::try_from(wpv).map_err(|_| WgpuError::InvalidInput("words_per_vertex exceeds u32"))
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct UnpackParams {
    vertex_count: u32,
    vertex_stride_u32: u32,
    attr_offset_u32: u32,
    ncomp: u32,

    src_offset_u32: u32,
    aux_offset_f32: u32,
    channel_stride_u32: u32,
    dispatch_row_stride: u32,

    qmask: u32,
    decorr: u32,
    palette_len: u32,
    _pad0: u32,

    mins: [f32; 4],
    scales: [f32; 4],
}

const _: () = {
    assert!(size_of::<UnpackParams>() == 80);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelKind {
    Quant16,
    OctNormal,
    PaletteF32,
    RawWords,
}

#[derive(Clone, Copy, Debug)]
struct PlannedDispatch {
    kernel: KernelKind,
    param_offset: u32,
    wg_x: u32,
    wg_y: u32,
}

#[inline]
fn align_up(value: u32, alignment: u32) -> u32 {
    let a = alignment.max(1);
    let rem = value % a;
    if rem == 0 {
        value
    } else {
        value.saturating_add(a - rem)
    }
}

pub(crate) fn check_storage_buffers_per_stage(
    limits: &wgpu::Limits,
    required: u32,
) -> Result<(), WgpuError> {
    if limits.max_storage_buffers_per_shader_stage < required {
        return Err(WgpuError::LimitExceeded(
            "device max_storage_buffers_per_shader_stage is below pipeline requirement",
        ));
    }
    Ok(())
}

pub(crate) fn check_compute_workgroup_size(
    limits: &wgpu::Limits,
    wg_size_x: u32,
) -> Result<(), WgpuError> {
    if limits.max_compute_workgroup_size_x < wg_size_x
        || limits.max_compute_invocations_per_workgroup < wg_size_x
    {
        return Err(WgpuError::LimitExceeded(
            "device compute workgroup size limit is below shader requirement",
        ));
    }
    Ok(())
}

pub(crate) fn check_buffer_size(
    limits: &wgpu::Limits,
    size: u64,
    what: &'static str,
) -> Result<(), WgpuError> {
    if size > limits.max_buffer_size {
        return Err(WgpuError::LimitExceeded(what));
    }
    Ok(())
}

pub(crate) fn check_storage_binding_size(
    limits: &wgpu::Limits,
    size: u64,
    what: &'static str,
) -> Result<(), WgpuError> {
    if size > limits.max_buffer_size || size > u64::from(limits.max_storage_buffer_binding_size) {
        return Err(WgpuError::LimitExceeded(what));
    }
    Ok(())
}

pub(crate) fn check_uniform_binding_size(
    limits: &wgpu::Limits,
    size: u64,
    what: &'static str,
) -> Result<(), WgpuError> {
    if size > limits.max_buffer_size || size > u64::from(limits.max_uniform_buffer_binding_size) {
        return Err(WgpuError::LimitExceeded(what));
    }
    Ok(())
}

pub(crate) fn check_workgroups(
    limits: &wgpu::Limits,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
) -> Result<(), WgpuError> {
    let max_dim = limits.max_compute_workgroups_per_dimension;
    if max_dim == 0 || wg_x > max_dim || wg_y > max_dim || wg_z > max_dim {
        return Err(WgpuError::LimitExceeded(
            "compute dispatch workgroups exceed device max_compute_workgroups_per_dimension",
        ));
    }
    Ok(())
}

#[inline]
fn compute_dispatch_grid_for_limits(
    vertex_count: u32,
    limits: &wgpu::Limits,
) -> Result<(u32, u32, u32), WgpuError> {
    let max_dim = limits
        .max_compute_workgroups_per_dimension
        .min(MAX_WG_PER_DIM);
    if max_dim == 0 {
        return Err(WgpuError::LimitExceeded(
            "device max_compute_workgroups_per_dimension is zero",
        ));
    }
    let total_wg = vertex_count.div_ceil(WG_SIZE).max(1);
    let wg_x = total_wg.min(max_dim);
    let wg_y = total_wg.div_ceil(wg_x);
    check_workgroups(limits, wg_x, wg_y, 1)?;
    let row_stride = wg_x
        .checked_mul(WG_SIZE)
        .ok_or(WgpuError::LimitExceeded("dispatch row stride overflow"))?;
    Ok((wg_x, wg_y, row_stride))
}

#[inline]
fn next_pow2_cap(needed: usize, min_cap: usize) -> usize {
    let base = needed.max(min_cap);
    base.checked_next_power_of_two().unwrap_or(base)
}

fn compute_ring_alloc_caps(
    limits: &wgpu::Limits,
    cur_param_bytes: usize,
    cur_src_words: usize,
    cur_palette_floats: usize,
    need_param_bytes: usize,
    need_src_words: usize,
    need_palette_floats: usize,
) -> Result<(usize, usize, usize), WgpuError> {
    check_storage_buffers_per_stage(limits, TIER1_STORAGE_BUFFERS_PER_STAGE)?;
    check_compute_workgroup_size(limits, WG_SIZE)?;
    check_uniform_binding_size(
        limits,
        size_of::<UnpackParams>() as u64,
        "UnpackParams exceeds device max_uniform_buffer_binding_size",
    )?;

    let max_buf = limits.max_buffer_size;
    let max_storage = max_buf.min(u64::from(limits.max_storage_buffer_binding_size));

    let need_param_u64 = (need_param_bytes as u64).max(16);
    if need_param_u64 > max_buf {
        return Err(WgpuError::LimitExceeded(
            "Tier 1 uniform param staging exceeds device max_buffer_size",
        ));
    }
    let new_param_bytes = if need_param_bytes > cur_param_bytes {
        let max_param_usize = usize::try_from(max_buf).unwrap_or(usize::MAX);
        let rounded =
            next_pow2_cap(need_param_bytes, size_of::<UnpackParams>()).min(max_param_usize);
        check_buffer_size(
            limits,
            (rounded as u64).max(16),
            "Tier 1 rounded uniform param capacity exceeds device max_buffer_size",
        )?;
        rounded
    } else {
        check_buffer_size(
            limits,
            (cur_param_bytes as u64).max(16),
            "Tier 1 uniform param ring buffer exceeds device max_buffer_size",
        )?;
        cur_param_bytes
    };

    let max_storage_words = usize::try_from(max_storage / 4).unwrap_or(usize::MAX);
    let need_src_bytes = (need_src_words as u64)
        .checked_mul(4)
        .ok_or(WgpuError::LimitExceeded(
            "Tier 1 source word buffer size overflow",
        ))?;
    if need_src_bytes.max(16) > max_storage {
        return Err(WgpuError::LimitExceeded(
            "Tier 1 source word buffer exceeds device storage buffer limit",
        ));
    }
    let new_src_words = if need_src_words > cur_src_words {
        let min_cap = INITIAL_SRC_WORDS.min(max_storage_words).max(4);
        let rounded = next_pow2_cap(need_src_words, min_cap).min(max_storage_words);
        let alloc_bytes = (rounded as u64)
            .checked_mul(4)
            .ok_or(WgpuError::LimitExceeded(
                "Tier 1 rounded source word buffer size overflow",
            ))?
            .max(16);
        check_storage_binding_size(
            limits,
            alloc_bytes,
            "Tier 1 rounded source word capacity exceeds device storage buffer limit",
        )?;
        rounded
    } else {
        let alloc_bytes = (cur_src_words as u64)
            .checked_mul(4)
            .ok_or(WgpuError::LimitExceeded(
                "Tier 1 source word buffer size overflow",
            ))?
            .max(16);
        check_storage_binding_size(
            limits,
            alloc_bytes,
            "Tier 1 source word ring buffer exceeds device storage buffer limit",
        )?;
        cur_src_words
    };

    let need_pal_bytes =
        (need_palette_floats as u64)
            .checked_mul(4)
            .ok_or(WgpuError::LimitExceeded(
                "Tier 1 palette buffer size overflow",
            ))?;
    if need_pal_bytes.max(16) > max_storage {
        return Err(WgpuError::LimitExceeded(
            "Tier 1 palette buffer exceeds device storage buffer limit",
        ));
    }
    let new_palette_floats = if need_palette_floats > cur_palette_floats {
        let min_cap = INITIAL_PALETTE_FLOATS.min(max_storage_words).max(4);
        let rounded = next_pow2_cap(need_palette_floats, min_cap).min(max_storage_words);
        let alloc_bytes = (rounded as u64)
            .checked_mul(4)
            .ok_or(WgpuError::LimitExceeded(
                "Tier 1 rounded palette buffer size overflow",
            ))?
            .max(16);
        check_storage_binding_size(
            limits,
            alloc_bytes,
            "Tier 1 rounded palette capacity exceeds device storage buffer limit",
        )?;
        rounded
    } else {
        let alloc_bytes = (cur_palette_floats as u64)
            .checked_mul(4)
            .ok_or(WgpuError::LimitExceeded(
                "Tier 1 palette buffer size overflow",
            ))?
            .max(16);
        check_storage_binding_size(
            limits,
            alloc_bytes,
            "Tier 1 palette ring buffer exceeds device storage buffer limit",
        )?;
        cur_palette_floats
    };

    Ok((new_param_bytes, new_src_words, new_palette_floats))
}

fn create_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

struct RingSlot {
    param_buf: wgpu::Buffer,
    param_cap_bytes: usize,
    src_buf: wgpu::Buffer,
    src_cap_words: usize,
    palette_buf: wgpu::Buffer,
    palette_cap_floats: usize,
}

impl RingSlot {
    fn new(
        device: &wgpu::Device,
        param_cap_bytes: usize,
        src_cap_words: usize,
        palette_cap_floats: usize,
    ) -> Self {
        let limits = device.limits();
        let max_buf = usize::try_from(limits.max_buffer_size).unwrap_or(usize::MAX);
        let max_storage_words = usize::try_from(
            limits
                .max_buffer_size
                .min(u64::from(limits.max_storage_buffer_binding_size))
                / 4,
        )
        .unwrap_or(usize::MAX);

        let param_cap_bytes = param_cap_bytes
            .max(size_of::<UnpackParams>())
            .min(max_buf.max(16));
        let src_cap_words = src_cap_words.max(4).min(max_storage_words.max(4));
        let palette_cap_floats = palette_cap_floats.max(4).min(max_storage_words.max(4));
        Self {
            param_buf: create_buf(
                device,
                "subsmp-ring-params",
                param_cap_bytes as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            param_cap_bytes,
            src_buf: create_buf(
                device,
                "subsmp-ring-src-words",
                (src_cap_words as u64).saturating_mul(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            src_cap_words,
            palette_buf: create_buf(
                device,
                "subsmp-ring-palette-f32",
                (palette_cap_floats as u64).saturating_mul(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            palette_cap_floats,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        limits: &wgpu::Limits,
        need_param_bytes: usize,
        need_src_words: usize,
        need_palette_floats: usize,
    ) -> Result<usize, WgpuError> {
        let (new_param_bytes, new_src_words, new_palette_floats) = compute_ring_alloc_caps(
            limits,
            self.param_cap_bytes,
            self.src_cap_words,
            self.palette_cap_floats,
            need_param_bytes,
            need_src_words,
            need_palette_floats,
        )?;

        let mut reallocs = 0usize;
        if new_param_bytes > self.param_cap_bytes {
            self.param_cap_bytes = new_param_bytes;
            self.param_buf = create_buf(
                device,
                "subsmp-ring-params",
                self.param_cap_bytes as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            reallocs += 1;
        }
        if new_src_words > self.src_cap_words {
            self.src_cap_words = new_src_words;
            self.src_buf = create_buf(
                device,
                "subsmp-ring-src-words",
                (self.src_cap_words as u64).saturating_mul(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            reallocs += 1;
        }
        if new_palette_floats > self.palette_cap_floats {
            self.palette_cap_floats = new_palette_floats;
            self.palette_buf = create_buf(
                device,
                "subsmp-ring-palette-f32",
                (self.palette_cap_floats as u64).saturating_mul(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            reallocs += 1;
        }
        Ok(reallocs)
    }
}

/// Reusable ring-buffered GPU upload slots for [`MeshUnpackPipeline`].
///
/// Mirrors `SubWindSplat::WgpuRingReconstructor`: once slot capacities fit the largest
/// primitive unpacked, subsequent unpack calls incur zero GPU buffer reallocations.
pub struct MeshUnpackRing {
    slots: Vec<RingSlot>,
    cursor: usize,
    realloc_count: usize,
    param_staging: Vec<u8>,
    src_staging: Vec<u32>,
    palette_staging: Vec<f32>,
    dispatches: Vec<PlannedDispatch>,
}

impl MeshUnpackRing {
    /// Create a double-buffered unpack ring with default initial capacities.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_slots(device, DEFAULT_RING_SLOTS)
    }

    /// Create an unpack ring with `slots` independent GPU upload slots (clamped to `>= 1`).
    pub fn with_slots(device: &wgpu::Device, slots: usize) -> Self {
        Self::with_capacity(
            device,
            slots,
            INITIAL_SRC_WORDS,
            INITIAL_PALETTE_FLOATS,
            INITIAL_DISPATCHES,
        )
    }

    /// Create an unpack ring with explicit initial per-slot capacities.
    pub fn with_capacity(
        device: &wgpu::Device,
        slots: usize,
        initial_src_words: usize,
        initial_palette_floats: usize,
        initial_dispatches: usize,
    ) -> Self {
        let slot_count = slots.max(1);
        let uniform_stride = align_up(
            size_of::<UnpackParams>() as u32,
            device.limits().min_uniform_buffer_offset_alignment.max(1),
        ) as usize;
        let param_cap_bytes = initial_dispatches.max(1).saturating_mul(uniform_stride);
        let mut ring_slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            ring_slots.push(RingSlot::new(
                device,
                param_cap_bytes,
                initial_src_words,
                initial_palette_floats,
            ));
        }
        Self {
            slots: ring_slots,
            cursor: 0,
            realloc_count: 0,
            param_staging: Vec::with_capacity(param_cap_bytes),
            src_staging: Vec::with_capacity(initial_src_words),
            palette_staging: Vec::with_capacity(initial_palette_floats),
            dispatches: Vec::with_capacity(initial_dispatches.max(8)),
        }
    }

    /// Number of independent ring upload slots.
    #[inline]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Total number of GPU buffer growth reallocations performed since creation.
    #[inline]
    pub fn realloc_count(&self) -> usize {
        self.realloc_count
    }

    /// Current `(param_cap_bytes, src_cap_words, palette_cap_floats)` for `slot`.
    pub fn slot_capacities(&self, slot: usize) -> Option<(usize, usize, usize)> {
        self.slots
            .get(slot)
            .map(|s| (s.param_cap_bytes, s.src_cap_words, s.palette_cap_floats))
    }
}

/// Validate a primitive against `layout` and pack all matched attributes into the CPU staging
/// buffers (`param_staging`, `src_staging`, `palette_staging`) and dispatch list.
#[allow(clippy::too_many_arguments)]
fn plan_prim_dispatches(
    prim: &QuantizedPrim,
    layout: &VertexLayout,
    uniform_stride: u32,
    limits: &wgpu::Limits,
    param_staging: &mut Vec<u8>,
    src_staging: &mut Vec<u32>,
    palette_staging: &mut Vec<f32>,
    dispatches: &mut Vec<PlannedDispatch>,
) -> Result<(), WgpuError> {
    layout.validate()?;
    param_staging.clear();
    src_staging.clear();
    palette_staging.clear();
    dispatches.clear();

    let vertex_count = prim.vertex_count as usize;
    let vertex_stride_u32 = layout.stride_bytes / 4;
    let (wg_x, wg_y, row_stride) = if prim.vertex_count > 0 {
        compute_dispatch_grid_for_limits(prim.vertex_count, limits)?
    } else {
        (0, 0, 0)
    };

    // Track claimed [start_byte, end_byte) ranges within a vertex to reject overlapping writes.
    let mut claimed_ranges: Vec<(u32, u32)> = Vec::with_capacity(layout.slots.len());

    for attr in &prim.attrs {
        let Some(slot) = layout.slot(&attr.name) else {
            continue;
        };
        if attr.count != prim.vertex_count {
            return Err(WgpuError::InvalidInput(
                "attribute count does not match primitive vertex_count",
            ));
        }
        let out_bytes = attr_output_bytes(attr)?;
        let slot_end = slot
            .offset_bytes
            .checked_add(out_bytes)
            .ok_or(WgpuError::InvalidInput("attribute slot offset overflow"))?;
        if slot_end > layout.stride_bytes {
            return Err(WgpuError::InvalidInput(
                "attribute width exceeds vertex layout stride_bytes",
            ));
        }
        for &(prev_start, prev_end) in &claimed_ranges {
            if slot.offset_bytes < prev_end && prev_start < slot_end {
                return Err(WgpuError::InvalidInput(
                    "vertex layout attribute slots overlap within vertex stride",
                ));
            }
        }
        claimed_ranges.push((slot.offset_bytes, slot_end));

        let attr_offset_u32 = slot.offset_bytes / 4;
        let src_offset_u32 = u32::try_from(src_staging.len())
            .map_err(|_| WgpuError::InvalidInput("source staging buffer exceeds u32 words"))?;
        let aux_offset_f32 = u32::try_from(palette_staging.len())
            .map_err(|_| WgpuError::InvalidInput("palette staging buffer exceeds u32 floats"))?;

        let (kernel, params) = match &attr.data {
            QuantizedAttrData::Quant16Soa {
                channels,
                mins,
                scales,
                qmask,
                decorr,
            } => {
                let ncomp = usize::from(attr.ncomp);
                if channels.len() != ncomp {
                    return Err(WgpuError::InvalidInput(
                        "Quant16Soa channel count does not match ncomp",
                    ));
                }
                if *decorr && ncomp < 3 {
                    return Err(WgpuError::InvalidInput(
                        "Quant16Soa decorr requires ncomp >= 3",
                    ));
                }
                for c in 0..ncomp {
                    if !mins[c].is_finite() || !scales[c].is_finite() {
                        return Err(WgpuError::InvalidInput(
                            "Quant16Soa mins/scales must be finite",
                        ));
                    }
                    if channels[c].len() != vertex_count {
                        return Err(WgpuError::InvalidInput(
                            "Quant16Soa channel length does not match vertex_count",
                        ));
                    }
                }
                let ch_stride = prim.vertex_count.div_ceil(2);
                if vertex_count > 0 {
                    for ch in channels {
                        pack_u16_words_into(ch, src_staging);
                    }
                }
                (
                    KernelKind::Quant16,
                    UnpackParams {
                        vertex_count: prim.vertex_count,
                        vertex_stride_u32,
                        attr_offset_u32,
                        ncomp: u32::from(attr.ncomp),
                        src_offset_u32,
                        aux_offset_f32: 0,
                        channel_stride_u32: ch_stride,
                        dispatch_row_stride: row_stride,
                        qmask: u32::from(*qmask),
                        decorr: u32::from(*decorr),
                        palette_len: 0,
                        _pad0: 0,
                        mins: *mins,
                        scales: *scales,
                    },
                )
            }
            QuantizedAttrData::OctNormal { qx, qy, inv_m } => {
                if attr.ncomp != 3 {
                    return Err(WgpuError::InvalidInput("OctNormal requires ncomp == 3"));
                }
                if qx.len() != vertex_count || qy.len() != vertex_count {
                    return Err(WgpuError::InvalidInput(
                        "OctNormal qx/qy length does not match vertex_count",
                    ));
                }
                if !inv_m.is_finite() || *inv_m <= 0.0 {
                    return Err(WgpuError::InvalidInput(
                        "OctNormal inv_m must be finite and positive",
                    ));
                }
                if vertex_count > 0 {
                    pack_i16_pair_words_into(qx, qy, src_staging)?;
                }
                (
                    KernelKind::OctNormal,
                    UnpackParams {
                        vertex_count: prim.vertex_count,
                        vertex_stride_u32,
                        attr_offset_u32,
                        ncomp: 3,
                        src_offset_u32,
                        aux_offset_f32: 0,
                        channel_stride_u32: 1,
                        dispatch_row_stride: row_stride,
                        qmask: 0,
                        decorr: 0,
                        palette_len: 0,
                        _pad0: 0,
                        mins: [*inv_m, 0.0, 0.0, 0.0],
                        scales: [0.0; 4],
                    },
                )
            }
            QuantizedAttrData::PaletteF32 { ids, palette } => {
                let ncomp = usize::from(attr.ncomp);
                if ids.len() != vertex_count {
                    return Err(WgpuError::InvalidInput(
                        "PaletteF32 ids length does not match vertex_count",
                    ));
                }
                if palette.is_empty() || !palette.len().is_multiple_of(ncomp) {
                    return Err(WgpuError::InvalidInput(
                        "PaletteF32 palette length must be a non-zero multiple of ncomp",
                    ));
                }
                let pal_len = palette.len() / ncomp;
                if vertex_count > 0 {
                    let max_id = ids.iter().copied().max().unwrap_or(0) as usize;
                    if max_id >= pal_len {
                        return Err(WgpuError::InvalidInput(
                            "PaletteF32 id exceeds palette entry count",
                        ));
                    }
                    pack_u16_words_into(ids, src_staging);
                    palette_staging.extend_from_slice(palette);
                }
                let pal_len_u32 = u32::try_from(pal_len)
                    .map_err(|_| WgpuError::InvalidInput("PaletteF32 palette too large"))?;
                (
                    KernelKind::PaletteF32,
                    UnpackParams {
                        vertex_count: prim.vertex_count,
                        vertex_stride_u32,
                        attr_offset_u32,
                        ncomp: u32::from(attr.ncomp),
                        src_offset_u32,
                        aux_offset_f32,
                        channel_stride_u32: 0,
                        dispatch_row_stride: row_stride,
                        qmask: 0,
                        decorr: 0,
                        palette_len: pal_len_u32,
                        _pad0: 0,
                        mins: [0.0; 4],
                        scales: [0.0; 4],
                    },
                )
            }
            QuantizedAttrData::RawBytes(bytes) => {
                let csize = comp_type_size(attr.comp_type)
                    .map_err(|_| WgpuError::InvalidInput("unsupported RawBytes component type"))?;
                let elem_bytes =
                    csize
                        .checked_mul(usize::from(attr.ncomp))
                        .ok_or(WgpuError::InvalidInput(
                            "raw attribute element size overflow",
                        ))?;
                let wpv = pack_raw_attr_words_into(bytes, vertex_count, elem_bytes, src_staging)?;
                (
                    KernelKind::RawWords,
                    UnpackParams {
                        vertex_count: prim.vertex_count,
                        vertex_stride_u32,
                        attr_offset_u32,
                        ncomp: u32::from(attr.ncomp),
                        src_offset_u32,
                        aux_offset_f32: 0,
                        channel_stride_u32: wpv,
                        dispatch_row_stride: row_stride,
                        qmask: 0,
                        decorr: 0,
                        palette_len: 0,
                        _pad0: 0,
                        mins: [0.0; 4],
                        scales: [0.0; 4],
                    },
                )
            }
        };

        if prim.vertex_count > 0 {
            let param_offset = u32::try_from(param_staging.len())
                .map_err(|_| WgpuError::InvalidInput("uniform staging offset exceeds u32"))?;
            param_staging.extend_from_slice(bytemuck::bytes_of(&params));
            param_staging.resize(param_offset as usize + uniform_stride as usize, 0);
            dispatches.push(PlannedDispatch {
                kernel,
                param_offset,
                wg_x,
                wg_y,
            });
        }
    }

    Ok(())
}

/// Prepare 4-byte-aligned index buffer bytes and [`wgpu::IndexFormat`] for a [`QuantizedPrim`].
fn prepare_index_upload(
    prim: &QuantizedPrim,
) -> Result<Option<(wgpu::IndexFormat, Vec<u8>)>, WgpuError> {
    if prim.index_count == 0 || prim.index_comp_type == 0 {
        return Ok(None);
    }
    let count = prim.index_count as usize;
    match prim.index_comp_type {
        5121 => {
            if prim.indices.len() != count {
                return Err(WgpuError::InvalidInput(
                    "u8 index buffer length does not match index_count",
                ));
            }
            // WebGPU has no Uint8 index format; widen cleanly to Uint16 and pad to 4-byte multiple.
            let mut bytes = Vec::with_capacity((count * 2).next_multiple_of(4));
            for &idx in &prim.indices {
                bytes.extend_from_slice(&u16::from(idx).to_le_bytes());
            }
            while !bytes.len().is_multiple_of(4) {
                bytes.push(0);
            }
            Ok(Some((wgpu::IndexFormat::Uint16, bytes)))
        }
        5123 => {
            let expected = count
                .checked_mul(2)
                .ok_or(WgpuError::InvalidInput("u16 index byte size overflow"))?;
            if prim.indices.len() != expected {
                return Err(WgpuError::InvalidInput(
                    "u16 index buffer length does not match index_count * 2",
                ));
            }
            let mut bytes = prim.indices.clone();
            while !bytes.len().is_multiple_of(4) {
                bytes.push(0);
            }
            Ok(Some((wgpu::IndexFormat::Uint16, bytes)))
        }
        5125 => {
            let expected = count
                .checked_mul(4)
                .ok_or(WgpuError::InvalidInput("u32 index byte size overflow"))?;
            if prim.indices.len() != expected {
                return Err(WgpuError::InvalidInput(
                    "u32 index buffer length does not match index_count * 4",
                ));
            }
            Ok(Some((wgpu::IndexFormat::Uint32, prim.indices.clone())))
        }
        _ => Err(WgpuError::InvalidInput("unsupported index component type")),
    }
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Compiled `wgpu` compute pipeline bundle for unpacking `SMP4` quantized primitives directly
/// into interleaved GPU vertex buffers.
pub struct MeshUnpackPipeline {
    bgl: wgpu::BindGroupLayout,
    quant16: wgpu::ComputePipeline,
    oct_normal: wgpu::ComputePipeline,
    palette_f32: wgpu::ComputePipeline,
    raw_words: wgpu::ComputePipeline,
    uniform_stride: u32,
}

impl MeshUnpackPipeline {
    /// Compile the WGSL vertex unpack shader module and all four compute pipelines once.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subsmp-vertex-unpack-wgsl"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_UNPACK_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subsmp-unpack-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(size_of::<UnpackParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subsmp-unpack-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let quant16 = create_compute_pipeline(
            device,
            "subsmp-unpack-quant16",
            &pipeline_layout,
            &shader,
            "unpack_quant16",
        );
        let oct_normal = create_compute_pipeline(
            device,
            "subsmp-unpack-oct-normal",
            &pipeline_layout,
            &shader,
            "unpack_oct_normal",
        );
        let palette_f32 = create_compute_pipeline(
            device,
            "subsmp-unpack-palette-f32",
            &pipeline_layout,
            &shader,
            "unpack_palette_f32",
        );
        let raw_words = create_compute_pipeline(
            device,
            "subsmp-unpack-raw-words",
            &pipeline_layout,
            &shader,
            "unpack_raw_words",
        );

        let uniform_stride = align_up(
            size_of::<UnpackParams>() as u32,
            device.limits().min_uniform_buffer_offset_alignment.max(1),
        );

        Self {
            bgl,
            quant16,
            oct_normal,
            palette_f32,
            raw_words,
            uniform_stride,
        }
    }

    /// Upload quantized planes of `prim` into the next slot of `ring` and record compute
    /// dispatches into `encoder` to unpack all attributes matched by `layout` directly into
    /// `dst_vbo` (which must have `wgpu::BufferUsages::STORAGE` and size at least
    /// `prim.vertex_count * layout.stride_bytes`).
    ///
    /// Note: Because `queue.write_buffer` stages uploads prior to `queue.submit`, do not
    /// record more than `ring.slots()` calls into the same unsubmitted `CommandEncoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_prim_to_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ring: &mut MeshUnpackRing,
        prim: &QuantizedPrim,
        layout: &VertexLayout,
        dst_vbo: &wgpu::Buffer,
    ) -> Result<(), WgpuError> {
        layout.validate()?;
        let limits = device.limits();
        check_storage_buffers_per_stage(&limits, TIER1_STORAGE_BUFFERS_PER_STAGE)?;
        check_compute_workgroup_size(&limits, WG_SIZE)?;

        if !dst_vbo.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(WgpuError::InvalidInput(
                "destination vertex buffer must include BufferUsages::STORAGE",
            ));
        }
        let required_vbo_bytes = u64::from(prim.vertex_count)
            .checked_mul(u64::from(layout.stride_bytes))
            .ok_or(WgpuError::InvalidInput(
                "destination VBO byte size overflow",
            ))?;
        if dst_vbo.size() < required_vbo_bytes {
            return Err(WgpuError::InvalidInput(
                "destination vertex buffer is smaller than vertex_count * stride_bytes",
            ));
        }
        check_storage_binding_size(
            &limits,
            dst_vbo.size(),
            "destination vertex buffer exceeds device storage buffer binding limit",
        )?;

        plan_prim_dispatches(
            prim,
            layout,
            self.uniform_stride,
            &limits,
            &mut ring.param_staging,
            &mut ring.src_staging,
            &mut ring.palette_staging,
            &mut ring.dispatches,
        )?;

        if ring.dispatches.is_empty() {
            return Ok(());
        }

        let slot_idx = ring.cursor % ring.slots.len();
        let reallocs = ring.slots[slot_idx].ensure_capacity(
            device,
            &limits,
            ring.param_staging.len(),
            ring.src_staging.len(),
            ring.palette_staging.len(),
        )?;
        ring.cursor = ring.cursor.wrapping_add(1);
        ring.realloc_count += reallocs;
        let slot = &ring.slots[slot_idx];

        queue.write_buffer(&slot.param_buf, 0, &ring.param_staging);
        if !ring.src_staging.is_empty() {
            queue.write_buffer(&slot.src_buf, 0, bytemuck::cast_slice(&ring.src_staging));
        }
        if !ring.palette_staging.is_empty() {
            queue.write_buffer(
                &slot.palette_buf,
                0,
                bytemuck::cast_slice(&ring.palette_staging),
            );
        }

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subsmp-unpack-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.param_buf,
                        offset: 0,
                        size: NonZeroU64::new(size_of::<UnpackParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slot.src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: slot.palette_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dst_vbo.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subsmp-vertex-unpack-pass"),
            timestamp_writes: None,
        });

        for d in &ring.dispatches {
            let pipeline = match d.kernel {
                KernelKind::Quant16 => &self.quant16,
                KernelKind::OctNormal => &self.oct_normal,
                KernelKind::PaletteF32 => &self.palette_f32,
                KernelKind::RawWords => &self.raw_words,
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[d.param_offset]);
            pass.dispatch_workgroups(d.wg_x, d.wg_y, 1);
        }

        Ok(())
    }

    /// Decode an `SMP4` byte stream via [`sub_meshpack_core::decode_quantized`], unpack every
    /// primitive's matched attributes on the GPU into newly allocated interleaved
    /// `VERTEX | STORAGE | COPY_SRC` vertex buffers, and upload each primitive's index buffer.
    ///
    /// Automatically batches command submissions by `ring.slots()` so multi-primitive meshes
    /// of any length unpack safely without overwriting in-flight ring slots.
    pub fn decode_smp_to_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ring: &mut MeshUnpackRing,
        smp_bytes: &[u8],
        layout: &VertexLayout,
    ) -> Result<Vec<GpuMeshBuffers>, WgpuError> {
        layout.validate()?;
        let limits = device.limits();
        check_storage_buffers_per_stage(&limits, TIER1_STORAGE_BUFFERS_PER_STAGE)?;
        check_compute_workgroup_size(&limits, WG_SIZE)?;

        let mesh = decode_quantized(smp_bytes).map_err(WgpuError::Decode)?;
        let mut results = Vec::with_capacity(mesh.prims.len());
        let max_batch = ring.slots();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subsmp-decode-smp-encoder"),
        });
        let mut in_batch = 0usize;

        for prim in &mesh.prims {
            let vbo_bytes = u64::from(prim.vertex_count)
                .checked_mul(u64::from(layout.stride_bytes))
                .ok_or(WgpuError::InvalidInput("VBO byte size overflow"))?;
            let vbo_alloc = vbo_bytes.max(16);
            check_storage_binding_size(
                &limits,
                vbo_alloc,
                "primitive vertex buffer exceeds device storage buffer binding limit",
            )?;
            let prepared_idx = prepare_index_upload(prim)?;
            if let Some((_, ref idx_bytes)) = prepared_idx {
                check_buffer_size(
                    &limits,
                    (idx_bytes.len() as u64).max(4),
                    "primitive index buffer exceeds device max_buffer_size",
                )?;
            }

            let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subsmp-prim-vbo"),
                size: vbo_alloc,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            self.unpack_prim_to_gpu(
                device,
                queue,
                &mut encoder,
                ring,
                prim,
                layout,
                &vertex_buffer,
            )?;

            let (index_buffer, index_format, index_count) =
                if let Some((fmt, idx_bytes)) = prepared_idx {
                    let ibo = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("subsmp-prim-ibo"),
                        size: (idx_bytes.len() as u64).max(4),
                        usage: wgpu::BufferUsages::INDEX
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&ibo, 0, &idx_bytes);
                    (Some(ibo), Some(fmt), prim.index_count)
                } else {
                    (None, None, 0)
                };

            results.push(GpuMeshBuffers {
                vertex_buffer,
                index_buffer,
                vertex_count: prim.vertex_count,
                index_count,
                index_format,
            });

            in_batch += 1;
            if in_batch >= max_batch {
                let finished = std::mem::replace(
                    &mut encoder,
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("subsmp-decode-smp-encoder"),
                    }),
                );
                queue.submit(std::iter::once(finished.finish()));
                in_batch = 0;
            }
        }

        if in_batch > 0 {
            queue.submit(std::iter::once(encoder.finish()));
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_u16_words_even_odd_and_empty() {
        assert!(pack_u16_words(&[]).is_empty());
        assert_eq!(pack_u16_words(&[0x1234]), vec![0x0000_1234]);
        assert_eq!(pack_u16_words(&[0x1234, 0xabcd]), vec![0xabcd_1234]);
        assert_eq!(
            pack_u16_words(&[0x0001, 0xffff, 0x8000]),
            vec![0xffff_0001, 0x0000_8000]
        );
    }

    #[test]
    fn pack_i16_pair_words_sign_and_error() {
        assert!(pack_i16_pair_words(&[], &[]).unwrap().is_empty());
        let words =
            pack_i16_pair_words(&[-511, 0, i16::MIN, i16::MAX], &[511, -1, -1, i16::MIN]).unwrap();
        assert_eq!(words.len(), 4);
        // Verify arithmetic shift sign-extension matches WGSL `unpack_oct_normal`.
        let expected = [
            (-511i32, 511i32),
            (0, -1),
            (i16::MIN as i32, -1),
            (i16::MAX as i32, i16::MIN as i32),
        ];
        for (w, (ex, ey)) in words.into_iter().zip(expected) {
            let qx = ((w << 16) as i32) >> 16;
            let qy = (w as i32) >> 16;
            assert_eq!((qx, qy), (ex, ey));
        }
        assert!(pack_i16_pair_words(&[1, 2], &[1]).is_err());
    }

    #[test]
    fn pack_raw_attr_words_aligned_and_padded() {
        // u8x4 (4 bytes/vertex = 1 word/vertex)
        let joints = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let (words, wpv) = pack_raw_attr_words(&joints, 2, 4).unwrap();
        assert_eq!(wpv, 1);
        assert_eq!(words, vec![0x0302_0100, 0x0706_0504]);

        // u8x3 (3 bytes/vertex -> zero-padded to 1 word/vertex)
        let rgb = vec![10u8, 20, 30, 40, 50, 60];
        let (words3, wpv3) = pack_raw_attr_words(&rgb, 2, 3).unwrap();
        assert_eq!(wpv3, 1);
        assert_eq!(words3, vec![0x001e_140a, 0x003c_3228]);

        // u16x3 (6 bytes/vertex -> zero-padded to 2 words/vertex)
        let v16x3: Vec<u8> = [1u16, 2, 3, 4, 5, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (words6, wpv6) = pack_raw_attr_words(&v16x3, 2, 6).unwrap();
        assert_eq!(wpv6, 2);
        assert_eq!(
            words6,
            vec![0x0002_0001, 0x0000_0003, 0x0005_0004, 0x0000_0006]
        );

        // Mismatched length rejected.
        assert!(pack_raw_attr_words(&[1, 2, 3], 2, 4).is_err());
        assert!(pack_raw_attr_words(&[], 0, 0).is_err());
    }

    #[test]
    fn vertex_layout_validation_and_bounds_rejection() {
        // Valid layout.
        let valid = VertexLayout::new(
            32,
            vec![
                AttrSlot::new("POSITION", 0),
                AttrSlot::new("NORMAL", 12),
                AttrSlot::new("TEXCOORD_0", 24),
            ],
        );
        assert!(valid.is_ok());

        // Zero or unaligned stride rejected.
        assert!(VertexLayout::new(0, vec![]).is_err());
        assert!(VertexLayout::new(14, vec![AttrSlot::new("POSITION", 0)]).is_err());

        // Unaligned offset, out-of-bounds offset, empty name, duplicate names rejected.
        assert!(VertexLayout::new(16, vec![AttrSlot::new("POSITION", 2)]).is_err());
        assert!(VertexLayout::new(16, vec![AttrSlot::new("POSITION", 16)]).is_err());
        assert!(VertexLayout::new(16, vec![AttrSlot::new("", 0)]).is_err());
        assert!(VertexLayout::new(
            32,
            vec![AttrSlot::new("POSITION", 0), AttrSlot::new("POSITION", 16)]
        )
        .is_err());
    }

    #[test]
    fn plan_prim_dispatches_rejects_overflow_overlap_and_bad_data() {
        let prim = QuantizedPrim {
            vertex_count: 3,
            index_count: 0,
            index_comp_type: 0,
            mode: 4,
            indices: Vec::new(),
            attrs: vec![
                QuantizedAttr {
                    name: "POSITION".into(),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 3,
                    data: QuantizedAttrData::Quant16Soa {
                        channels: vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]],
                        mins: [0.0; 4],
                        scales: [1.0; 4],
                        qmask: 0xffff,
                        decorr: false,
                    },
                },
                QuantizedAttr {
                    name: "NORMAL".into(),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 3,
                    data: QuantizedAttrData::OctNormal {
                        qx: vec![0, 0, 0],
                        qy: vec![0, 0, 0],
                        inv_m: 1.0 / 511.0,
                    },
                },
            ],
        };

        let mut p = Vec::new();
        let mut s = Vec::new();
        let mut pal = Vec::new();
        let mut d = Vec::new();

        let default_limits = wgpu::Limits::default();

        // Attribute overflows stride (POSITION needs 12B at offset 8 -> 20 > 16).
        let overflow = VertexLayout::new(16, vec![AttrSlot::new("POSITION", 8)]).unwrap();
        assert!(plan_prim_dispatches(
            &prim,
            &overflow,
            256,
            &default_limits,
            &mut p,
            &mut s,
            &mut pal,
            &mut d
        )
        .is_err());

        // Overlapping slots (POSITION at 0..12 overlaps NORMAL at 8..20).
        let overlap = VertexLayout::new(
            24,
            vec![AttrSlot::new("POSITION", 0), AttrSlot::new("NORMAL", 8)],
        )
        .unwrap();
        assert!(plan_prim_dispatches(
            &prim,
            &overlap,
            256,
            &default_limits,
            &mut p,
            &mut s,
            &mut pal,
            &mut d
        )
        .is_err());

        // Tight auto layout succeeds and produces 2 dispatches.
        let tight = VertexLayout::from_prim(&prim).unwrap();
        assert_eq!(tight.stride_bytes, 24);
        plan_prim_dispatches(
            &prim,
            &tight,
            256,
            &default_limits,
            &mut p,
            &mut s,
            &mut pal,
            &mut d,
        )
        .unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].kernel, KernelKind::Quant16);
        assert_eq!(d[1].kernel, KernelKind::OctNormal);
        assert_eq!(d[0].param_offset, 0);
        assert_eq!(d[1].param_offset, 256);
    }

    #[test]
    fn tier1_device_limit_checks_return_limit_exceeded() {
        let limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 2,
            ..Default::default()
        };
        assert!(matches!(
            compute_ring_alloc_caps(&limits, 256, 64, 64, 256, 64, 64),
            Err(WgpuError::LimitExceeded(_))
        ));

        // Rounded ring capacity clamps to max_storage_buffer_binding_size when needed fits,
        // and returns LimitExceeded when needed exceeds the limit.
        let storage_limits = wgpu::Limits {
            max_storage_buffer_binding_size: 10_000, // 2500 words
            max_buffer_size: 10_000,
            ..Default::default()
        };
        let (_p, src_words, _pal) =
            compute_ring_alloc_caps(&storage_limits, 256, 64, 64, 256, 2000, 64).unwrap();
        // next_pow2_cap(2000) == 2048 <= 2500 words.
        assert_eq!(src_words, 2048);
        let (_p2, src_words2, _pal2) =
            compute_ring_alloc_caps(&storage_limits, 256, 64, 64, 256, 2200, 64).unwrap();
        // next_pow2_cap(2200) == 4096 would exceed 2500 words -> safely clamped to 2500!
        assert_eq!(src_words2, 2500);
        assert!(matches!(
            compute_ring_alloc_caps(&storage_limits, 256, 64, 64, 256, 2501, 64),
            Err(WgpuError::LimitExceeded(_))
        ));

        // max_buffer_size exceeded by uniform param staging.
        let buf_limits = wgpu::Limits {
            max_buffer_size: 512,
            ..Default::default()
        };
        assert!(matches!(
            compute_ring_alloc_caps(&buf_limits, 256, 16, 16, 1024, 16, 16),
            Err(WgpuError::LimitExceeded(_))
        ));

        // max_compute_workgroups_per_dimension exceeded.
        let wg_limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 4,
            ..Default::default()
        };
        // 4 * 4 * 256 = 4096 vertices fits; 4097 requires 17 workgroups -> wg_x=4, wg_y=5 > 4.
        assert_eq!(
            compute_dispatch_grid_for_limits(4096, &wg_limits).unwrap(),
            (4, 4, 1024)
        );
        assert!(matches!(
            compute_dispatch_grid_for_limits(4097, &wg_limits),
            Err(WgpuError::LimitExceeded(_))
        ));
    }

    #[test]
    fn prepare_index_upload_widens_u8_and_pads_odd_u16() {
        let prim_u8 = QuantizedPrim {
            vertex_count: 3,
            index_count: 3,
            index_comp_type: 5121,
            mode: 4,
            indices: vec![0, 1, 2],
            attrs: Vec::new(),
        };
        let (fmt, bytes) = prepare_index_upload(&prim_u8).unwrap().unwrap();
        assert_eq!(fmt, wgpu::IndexFormat::Uint16);
        assert_eq!(bytes.len(), 8); // 3 * 2 = 6 -> padded to 8
        assert_eq!(&bytes[0..6], &[0, 0, 1, 0, 2, 0]);
        assert_eq!(&bytes[6..8], &[0, 0]);

        let prim_u16 = QuantizedPrim {
            vertex_count: 3,
            index_count: 3,
            index_comp_type: 5123,
            mode: 4,
            indices: vec![0, 0, 1, 0, 2, 0],
            attrs: Vec::new(),
        };
        let (fmt16, bytes16) = prepare_index_upload(&prim_u16).unwrap().unwrap();
        assert_eq!(fmt16, wgpu::IndexFormat::Uint16);
        assert_eq!(bytes16.len(), 8);
    }
}
