//! Tier 2 self-contained GPU meshlet culling and decompression compute pipeline.
//!
//! Uploads ONLY compressed meshlet descriptors (`64 B` each) and compact bit-packed meshlet
//! payloads to VRAM, then runs a single baseline-WebGPU compute dispatch (`@workgroup_size(64, 1, 1)`,
//! 1 workgroup = 1 meshlet) that performs:
//! 1. Independent per-meshlet frustum-plane and normal-cone backface culling on thread `0`
//!    (supporting frustum-only for double-sided materials, flipped winding for mirrored transforms,
//!    and orthographic projection along a constant view direction).
//! 2. Atomic triangle-index reservation into `DrawIndexedIndirectArgs`.
//! 3. Early-exit for culled meshlets (`workgroupBarrier()` + return before touching payload).
//! 4. O(1) bit-unpacked, crack-free global-grid position decode + optional 10-bit octahedral
//!    normal decode directly into a `VERTEX | STORAGE` vertex buffer.
//! 5. Compacted `u32` triangle index emission directly into an `INDEX | STORAGE` index buffer.

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_meshpack_core::{validate_gpu_meshlet_pack, GpuMeshletDesc, GpuMeshletPack};

use crate::{
    check_compute_workgroup_size, check_storage_binding_size, check_storage_buffers_per_stage,
    check_uniform_binding_size, check_workgroups, WgpuError,
};

/// WGSL compute shader source for Tier 2 self-contained GPU meshlet cull + unpack.
pub const MESHLET_UNPACK_WGSL: &str = include_str!("shaders/meshlet_unpack.wgsl");

/// Compute workgroup size (1 workgroup = 1 meshlet, up to 64 vertices / 126 triangles).
pub const MESHLET_WORKGROUP_SIZE: u32 = 64;

/// Bit 0 of `FrustumCullConfig::cull_flags`: enable 6-plane frustum culling.
pub const CULL_FLAG_FRUSTUM: u32 = 1 << 0;
/// Bit 1 of `FrustumCullConfig::cull_flags`: enable backface normal-cone culling.
pub const CULL_FLAG_CONE: u32 = 1 << 1;
/// Bit 2 of `FrustumCullConfig::cull_flags`: invert cone normal axis (mirrored transform / reversed winding).
pub const CULL_FLAG_FLIP_WINDING: u32 = 1 << 2;
/// Bit 3 of `FrustumCullConfig::cull_flags`: orthographic cone culling using `view_dir` instead of `sphere - camera_pos`.
pub const CULL_FLAG_ORTHOGRAPHIC: u32 = 1 << 3;

const ALL_CULL_FLAGS: u32 =
    CULL_FLAG_FRUSTUM | CULL_FLAG_CONE | CULL_FLAG_FLIP_WINDING | CULL_FLAG_ORTHOGRAPHIC;
const MAX_WG_PER_DIM: u32 = 65_535;
const TIER2_STORAGE_BUFFERS_PER_STAGE: u32 = 5;
const OCT_10_INV_M: f32 = 1.0 / 511.0;

/// GPU-layout mirror of [`wgpu::util::DrawIndexedIndirectArgs`] (`20` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    /// Number of compacted triangle indices emitted by visible meshlets.
    pub index_count: u32,
    /// Number of instances to draw (reset to `1` on each dispatch).
    pub instance_count: u32,
    /// First index in the index buffer (`0`).
    pub first_index: u32,
    /// Base vertex offset (`0`).
    pub base_vertex: i32,
    /// First instance index (`0`).
    pub first_instance: u32,
}

const _: () = {
    assert!(size_of::<DrawIndexedIndirectArgs>() == 20);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct MeshletDescPod {
    bound_sphere: [f32; 4],
    normal_cone: [f32; 4],
    base_qpos_x: u32,
    base_qpos_y: u32,
    base_qpos_z: u32,
    packed_meta: u32,
    payload_word_off: u32,
    vertex_out_off: u32,
    index_out_off: u32,
    payload_words: u32,
}

const _: () = {
    assert!(size_of::<MeshletDescPod>() == 64);
    assert!(size_of::<GpuMeshletDesc>() == 64);
};

impl From<&GpuMeshletDesc> for MeshletDescPod {
    #[inline]
    fn from(d: &GpuMeshletDesc) -> Self {
        Self {
            bound_sphere: d.bound_sphere,
            normal_cone: d.normal_cone,
            base_qpos_x: d.base_qpos_x,
            base_qpos_y: d.base_qpos_y,
            base_qpos_z: d.base_qpos_z,
            packed_meta: d.packed_meta,
            payload_word_off: d.payload_word_off,
            vertex_out_off: d.vertex_out_off,
            index_out_off: d.index_out_off,
            payload_words: d.payload_words,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct MeshletCullParams {
    frustum_planes: [[f32; 4]; 6],
    camera_pos: [f32; 4],
    view_dir: [f32; 4],
    grid_min: [f32; 4],
    grid_step: [f32; 4],
    meshlet_count: u32,
    has_normals: u32,
    vertex_stride_u32: u32,
    dispatch_row_stride: u32,
    cull_flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(size_of::<MeshletCullParams>() == 192);
};

/// Frustum and backface normal-cone culling configuration for [`GpuMeshletPipeline::dispatch_cull_and_decode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumCullConfig {
    /// Six frustum planes `[a, b, c, d]` normalized so `ax + by + cz + d >= -radius` is inside.
    pub frustum_planes: [[f32; 4]; 6],
    /// Camera world/object-space position used for perspective backface normal-cone culling.
    pub camera_pos: [f32; 3],
    /// View direction pointing from camera toward the scene (used when [`CULL_FLAG_ORTHOGRAPHIC`] is set).
    pub view_dir: [f32; 3],
    /// Bitmask controlling culling stages and projection semantics:
    /// - [`CULL_FLAG_FRUSTUM`] (`1 << 0`): enable 6-plane frustum culling
    /// - [`CULL_FLAG_CONE`] (`1 << 1`): enable backface normal-cone culling
    /// - [`CULL_FLAG_FLIP_WINDING`] (`1 << 2`): invert cone normal (mirrored transforms / CW front faces)
    /// - [`CULL_FLAG_ORTHOGRAPHIC`] (`1 << 3`): use `view_dir` instead of `sphere.xyz - camera_pos.xyz`
    pub cull_flags: u32,
}

impl Default for FrustumCullConfig {
    fn default() -> Self {
        Self::no_cull()
    }
}

impl FrustumCullConfig {
    /// Decode every meshlet with frustum and normal-cone culling disabled.
    pub const fn no_cull() -> Self {
        Self {
            frustum_planes: [[0.0; 4]; 6],
            camera_pos: [0.0; 3],
            view_dir: [0.0, 0.0, -1.0],
            cull_flags: 0,
        }
    }

    /// Enable perspective frustum and normal-cone culling with caller-supplied normalized planes
    /// and camera position.
    pub const fn new(frustum_planes: [[f32; 4]; 6], camera_pos: [f32; 3]) -> Self {
        Self {
            frustum_planes,
            camera_pos,
            view_dir: [0.0, 0.0, -1.0],
            cull_flags: CULL_FLAG_FRUSTUM | CULL_FLAG_CONE,
        }
    }

    /// Enable 6-plane frustum culling only (cone culling disabled — safe for double-sided materials).
    pub const fn frustum_only(frustum_planes: [[f32; 4]; 6]) -> Self {
        Self {
            frustum_planes,
            camera_pos: [0.0; 3],
            view_dir: [0.0, 0.0, -1.0],
            cull_flags: CULL_FLAG_FRUSTUM,
        }
    }

    /// Enable perspective backface normal-cone culling only (frustum planes disabled).
    pub const fn cone_only(camera_pos: [f32; 3]) -> Self {
        Self {
            frustum_planes: [[0.0; 4]; 6],
            camera_pos,
            view_dir: [0.0, 0.0, -1.0],
            cull_flags: CULL_FLAG_CONE,
        }
    }

    /// Enable orthographic frustum + backface normal-cone culling along `view_dir`
    /// (pointing from camera toward the scene).
    pub const fn orthographic(frustum_planes: [[f32; 4]; 6], view_dir: [f32; 3]) -> Self {
        Self {
            frustum_planes,
            camera_pos: [0.0; 3],
            view_dir,
            cull_flags: CULL_FLAG_FRUSTUM | CULL_FLAG_CONE | CULL_FLAG_ORTHOGRAPHIC,
        }
    }

    /// Enable orthographic backface normal-cone culling only along `view_dir`.
    pub const fn orthographic_cone_only(view_dir: [f32; 3]) -> Self {
        Self {
            frustum_planes: [[0.0; 4]; 6],
            camera_pos: [0.0; 3],
            view_dir,
            cull_flags: CULL_FLAG_CONE | CULL_FLAG_ORTHOGRAPHIC,
        }
    }

    /// Return a copy with [`CULL_FLAG_FRUSTUM`] enabled or disabled.
    #[inline]
    pub const fn with_frustum_cull(mut self, enable: bool) -> Self {
        if enable {
            self.cull_flags |= CULL_FLAG_FRUSTUM;
        } else {
            self.cull_flags &= !CULL_FLAG_FRUSTUM;
        }
        self
    }

    /// Return a copy with [`CULL_FLAG_CONE`] enabled or disabled.
    #[inline]
    pub const fn with_cone_cull(mut self, enable: bool) -> Self {
        if enable {
            self.cull_flags |= CULL_FLAG_CONE;
        } else {
            self.cull_flags &= !CULL_FLAG_CONE;
        }
        self
    }

    /// Return a copy with [`CULL_FLAG_FLIP_WINDING`] enabled or disabled.
    #[inline]
    pub const fn with_flip_winding(mut self, flip: bool) -> Self {
        if flip {
            self.cull_flags |= CULL_FLAG_FLIP_WINDING;
        } else {
            self.cull_flags &= !CULL_FLAG_FLIP_WINDING;
        }
        self
    }

    /// Return a copy configured for orthographic projection along `view_dir`.
    #[inline]
    pub const fn with_orthographic(mut self, view_dir: [f32; 3]) -> Self {
        self.view_dir = view_dir;
        self.cull_flags |= CULL_FLAG_ORTHOGRAPHIC;
        self
    }

    /// Extract 6 normalized frustum planes from a column-major WebGPU (`z in [0, 1]`)
    /// view-projection matrix.
    pub fn extract_frustum_planes(view_proj: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
        let row = |r: usize| {
            [
                view_proj[0][r],
                view_proj[1][r],
                view_proj[2][r],
                view_proj[3][r],
            ]
        };
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);

        let normalize_plane = |p: [f32; 4]| -> [f32; 4] {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if len > 1e-20 {
                [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        };
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];

        [
            normalize_plane(add(r3, r0)), // Left:   x >= -w
            normalize_plane(sub(r3, r0)), // Right:  x <=  w
            normalize_plane(add(r3, r1)), // Bottom: y >= -w
            normalize_plane(sub(r3, r1)), // Top:    y <=  w
            normalize_plane(r2),          // Near:   z >=  0 (WebGPU NDC)
            normalize_plane(sub(r3, r2)), // Far:    z <=  w
        ]
    }

    /// Extract 6 normalized frustum planes from a column-major WebGPU (`z in [0, 1]`)
    /// view-projection matrix and enable frustum + perspective backface cone culling.
    pub fn from_view_proj(view_proj: [[f32; 4]; 4], camera_pos: [f32; 3]) -> Self {
        Self::new(Self::extract_frustum_planes(view_proj), camera_pos)
    }

    /// Extract 6 normalized frustum planes from a column-major WebGPU (`z in [0, 1]`)
    /// view-projection matrix and enable frustum culling only (double-sided safe).
    pub fn from_view_proj_frustum_only(view_proj: [[f32; 4]; 4]) -> Self {
        Self::frustum_only(Self::extract_frustum_planes(view_proj))
    }

    /// Validate bitflags and floating-point fields for GPU dispatch.
    fn validate(&self) -> Result<[f32; 3], WgpuError> {
        if (self.cull_flags & !ALL_CULL_FLAGS) != 0 {
            return Err(WgpuError::InvalidInput(
                "FrustumCullConfig contains unknown cull_flags bits",
            ));
        }
        if (self.cull_flags & CULL_FLAG_FRUSTUM) != 0
            && self
                .frustum_planes
                .iter()
                .any(|p| p.iter().any(|v| !v.is_finite()))
        {
            return Err(WgpuError::InvalidInput(
                "FrustumCullConfig frustum_planes must be finite",
            ));
        }
        let mut norm_view_dir = [0.0, 0.0, -1.0];
        if (self.cull_flags & CULL_FLAG_CONE) != 0 {
            if (self.cull_flags & CULL_FLAG_ORTHOGRAPHIC) != 0 {
                if self.view_dir.iter().any(|v| !v.is_finite()) {
                    return Err(WgpuError::InvalidInput(
                        "FrustumCullConfig view_dir must be finite",
                    ));
                }
                let max_abs = self.view_dir[0]
                    .abs()
                    .max(self.view_dir[1].abs())
                    .max(self.view_dir[2].abs());
                if max_abs <= 1e-20 {
                    return Err(WgpuError::InvalidInput(
                        "FrustumCullConfig view_dir must be non-zero for orthographic cone culling",
                    ));
                }
                let sx = self.view_dir[0] / max_abs;
                let sy = self.view_dir[1] / max_abs;
                let sz = self.view_dir[2] / max_abs;
                let len = (sx * sx + sy * sy + sz * sz).sqrt();
                if !len.is_finite() || len <= 1e-20 {
                    return Err(WgpuError::InvalidInput(
                        "FrustumCullConfig view_dir must be non-zero for orthographic cone culling",
                    ));
                }
                norm_view_dir = [sx / len, sy / len, sz / len];
            } else if self.camera_pos.iter().any(|v| !v.is_finite()) {
                return Err(WgpuError::InvalidInput(
                    "FrustumCullConfig camera_pos must be finite",
                ));
            }
        }
        Ok(norm_view_dir)
    }
}

/// CPU reference matching the exact culling predicate in `meshlet_unpack.wgsl`.
/// Returns `true` if `desc` is visible under `cfg`, `false` if culled.
pub fn cull_meshlet_with_config(desc: &GpuMeshletDesc, cfg: &FrustumCullConfig) -> bool {
    let do_frustum = (cfg.cull_flags & CULL_FLAG_FRUSTUM) != 0;
    let do_cone = (cfg.cull_flags & CULL_FLAG_CONE) != 0;
    let flip_winding = (cfg.cull_flags & CULL_FLAG_FLIP_WINDING) != 0;
    let is_ortho = (cfg.cull_flags & CULL_FLAG_ORTHOGRAPHIC) != 0;

    let [cx, cy, cz, radius] = desc.bound_sphere;
    if do_frustum {
        for plane in &cfg.frustum_planes {
            let d = plane[0] * cx + plane[1] * cy + plane[2] * cz + plane[3];
            if d < -radius {
                return false;
            }
        }
    }

    if do_cone {
        let cutoff = desc.normal_cone[3];
        if cutoff < 1.0 {
            let axis = if flip_winding {
                [
                    -desc.normal_cone[0],
                    -desc.normal_cone[1],
                    -desc.normal_cone[2],
                ]
            } else {
                [
                    desc.normal_cone[0],
                    desc.normal_cone[1],
                    desc.normal_cone[2],
                ]
            };
            if is_ortho {
                let [vx, vy, vz] = cfg.view_dir;
                let vlen = (vx * vx + vy * vy + vz * vz).sqrt();
                if vlen > 1e-20 && (vx * axis[0] + vy * axis[1] + vz * axis[2]) >= cutoff * vlen {
                    return false;
                }
            } else {
                let vx = cx - cfg.camera_pos[0];
                let vy = cy - cfg.camera_pos[1];
                let vz = cz - cfg.camera_pos[2];
                let dist = (vx * vx + vy * vy + vz * vz).sqrt();
                if dist > radius && dist > 1e-30 {
                    let dx = vx / dist;
                    let dy = vy / dist;
                    let dz = vz / dist;
                    let sin_t = cutoff.max(0.0);
                    let cos_alpha = dx * axis[0] + dy * axis[1] + dz * axis[2];
                    if cos_alpha >= sin_t {
                        let cx_p = dy * axis[2] - dz * axis[1];
                        let cy_p = dz * axis[0] - dx * axis[2];
                        let cz_p = dx * axis[1] - dy * axis[0];
                        let sin_alpha = (cx_p * cx_p + cy_p * cy_p + cz_p * cz_p).sqrt();
                        let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
                        if (cos_alpha * cos_t - sin_alpha * sin_t) * dist >= radius {
                            return false;
                        }
                    }
                }
            }
        }
    }

    true
}

/// VRAM-resident compressed meshlet buffers + decoded output and indirect draw buffers.
#[derive(Debug)]
pub struct GpuMeshletBuffers {
    /// Compressed meshlet descriptor table (`64 B` per meshlet, `STORAGE | COPY_DST`).
    pub desc_buf: wgpu::Buffer,
    /// Compressed meshlet bitstreams (`STORAGE | COPY_DST`).
    pub payload_buf: wgpu::Buffer,
    /// Uniform parameter buffer for per-dispatch cull parameters (`UNIFORM | COPY_DST`).
    pub params_buf: wgpu::Buffer,
    /// Unpacked vertex output (`VERTEX | STORAGE | COPY_SRC`), interleaved `[pos.xyz]` (12 B)
    /// or `[pos.xyz, norm.xyz]` (24 B).
    pub vertex_buf: wgpu::Buffer,
    /// Compacted `u32` triangle index output (`INDEX | STORAGE | COPY_SRC`).
    pub index_buf: wgpu::Buffer,
    /// Indirect draw arguments (`INDIRECT | STORAGE | COPY_DST | COPY_SRC`, `20 B`).
    pub indirect_buf: wgpu::Buffer,
    /// Pre-built compute bind group linking all 6 buffers.
    pub bind_group: wgpu::BindGroup,
    /// Number of meshlets uploaded into `desc_buf`.
    pub meshlet_count: u32,
    /// Total flat unpacked vertex count allocated in `vertex_buf`.
    pub total_vertices: u32,
    /// Maximum unpacked triangle index count allocated in `index_buf`.
    pub total_indices: u32,
    /// Whether octahedral normals are present and unpacked into `vertex_buf`.
    pub has_normals: bool,
    /// Output vertex stride in `u32` words (`6` when `has_normals`, `3` otherwise).
    pub vertex_stride_u32: u32,
    /// Global quantization grid minimum `[x, y, z]`.
    pub grid_min: [f32; 3],
    /// Global quantization grid step `[dx, dy, dz]`.
    pub grid_step: [f32; 3],
    /// Compressed VRAM footprint (`desc_buf + payload_buf`) in bytes.
    pub compressed_vram_bytes: u64,
    /// Equivalent uncompressed flat VBO + `u32` IBO footprint in bytes.
    pub uncompressed_vram_bytes: u64,
}

impl GpuMeshletBuffers {
    /// Output vertex stride in bytes (`24` with normals, `12` without).
    #[inline]
    pub const fn vertex_stride_bytes(&self) -> u32 {
        self.vertex_stride_u32 * 4
    }
}

fn validate_meshlet_pack(pack: &GpuMeshletPack) -> Result<(), WgpuError> {
    validate_gpu_meshlet_pack(pack).map_err(WgpuError::InvalidInput)?;
    if u32::try_from(pack.meshlets.len()).is_err() {
        return Err(WgpuError::InvalidInput(
            "GpuMeshletPack meshlet count exceeds u32",
        ));
    }
    Ok(())
}

#[inline]
fn compute_meshlet_dispatch_grid_for_limits(
    meshlet_count: u32,
    limits: &wgpu::Limits,
) -> Result<(u32, u32), WgpuError> {
    if meshlet_count == 0 {
        return Ok((0, 0));
    }
    let max_dim = limits
        .max_compute_workgroups_per_dimension
        .min(MAX_WG_PER_DIM);
    if max_dim == 0 {
        return Err(WgpuError::LimitExceeded(
            "device max_compute_workgroups_per_dimension is zero",
        ));
    }
    let (wg_x, wg_y) = if meshlet_count <= max_dim {
        (meshlet_count, 1)
    } else {
        (max_dim, meshlet_count.div_ceil(max_dim))
    };
    check_workgroups(limits, wg_x, wg_y, 1)?;
    Ok((wg_x, wg_y))
}

fn validate_meshlet_device_limits(
    limits: &wgpu::Limits,
    meshlet_count: u32,
    desc_alloc: u64,
    payload_alloc: u64,
    vertex_alloc: u64,
    index_alloc: u64,
) -> Result<(u32, u32), WgpuError> {
    check_storage_buffers_per_stage(limits, TIER2_STORAGE_BUFFERS_PER_STAGE)?;
    check_compute_workgroup_size(limits, MESHLET_WORKGROUP_SIZE)?;
    check_uniform_binding_size(
        limits,
        size_of::<MeshletCullParams>() as u64,
        "MeshletCullParams exceeds device uniform buffer limit",
    )?;
    check_storage_binding_size(
        limits,
        desc_alloc,
        "meshlet descriptor buffer exceeds device storage buffer limit",
    )?;
    check_storage_binding_size(
        limits,
        payload_alloc,
        "meshlet payload buffer exceeds device storage buffer limit",
    )?;
    check_storage_binding_size(
        limits,
        vertex_alloc,
        "meshlet output vertex buffer exceeds device storage buffer limit",
    )?;
    check_storage_binding_size(
        limits,
        index_alloc,
        "meshlet output index buffer exceeds device storage buffer limit",
    )?;
    check_storage_binding_size(
        limits,
        size_of::<DrawIndexedIndirectArgs>() as u64,
        "meshlet indirect buffer exceeds device storage buffer limit",
    )?;
    compute_meshlet_dispatch_grid_for_limits(meshlet_count, limits)
}

/// Compiled `wgpu` compute pipeline for Tier 2 self-contained GPU meshlet cull + decode.
pub struct GpuMeshletPipeline {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    reset_indirect_buf: wgpu::Buffer,
}

impl GpuMeshletPipeline {
    /// Compile `meshlet_unpack.wgsl` and create the Tier 2 meshlet compute pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subsmp-meshlet-unpack-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MESHLET_UNPACK_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subsmp-meshlet-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<MeshletCullParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<MeshletDescPod>() as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            size_of::<DrawIndexedIndirectArgs>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subsmp-meshlet-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subsmp-meshlet-cull-and-unpack"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("meshlet_cull_and_unpack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let reset_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-reset-indirect"),
            size: size_of::<DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let reset_args = DrawIndexedIndirectArgs {
                index_count: 0,
                instance_count: 1,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            };
            reset_indirect_buf
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytemuck::bytes_of(&reset_args));
        }
        reset_indirect_buf.unmap();

        Self {
            bgl,
            pipeline,
            reset_indirect_buf,
        }
    }

    /// Upload ONLY the compressed meshlet descriptors and bitstreams from `pack` into VRAM,
    /// and allocate destination vertex, index, and indirect-draw buffers.
    pub fn upload_meshlet_pack(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pack: &GpuMeshletPack,
    ) -> Result<GpuMeshletBuffers, WgpuError> {
        validate_meshlet_pack(pack)?;

        let meshlet_count = pack.meshlets.len() as u32;
        let vertex_stride_u32 = if pack.has_normals { 6u32 } else { 3u32 };

        let desc_bytes = (pack.meshlets.len() as u64)
            .checked_mul(size_of::<MeshletDescPod>() as u64)
            .ok_or(WgpuError::InvalidInput(
                "meshlet descriptor byte size overflow",
            ))?;
        let payload_bytes =
            (pack.payload_words.len() as u64)
                .checked_mul(4)
                .ok_or(WgpuError::InvalidInput(
                    "meshlet payload byte size overflow",
                ))?;
        let vertex_bytes = u64::from(pack.total_vertices)
            .checked_mul(u64::from(vertex_stride_u32) * 4)
            .ok_or(WgpuError::InvalidInput(
                "meshlet vertex buffer size overflow",
            ))?;
        let index_bytes =
            u64::from(pack.total_indices)
                .checked_mul(4)
                .ok_or(WgpuError::InvalidInput(
                    "meshlet index buffer size overflow",
                ))?;

        let desc_alloc = desc_bytes.max(size_of::<MeshletDescPod>() as u64);
        let payload_alloc = payload_bytes.max(4);
        let vertex_alloc = vertex_bytes.max(16);
        let index_alloc = index_bytes.max(16);

        let limits = device.limits();
        validate_meshlet_device_limits(
            &limits,
            meshlet_count,
            desc_alloc,
            payload_alloc,
            vertex_alloc,
            index_alloc,
        )?;

        let desc_pods: Vec<MeshletDescPod> =
            pack.meshlets.iter().map(MeshletDescPod::from).collect();

        let desc_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-desc"),
            size: desc_alloc,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !desc_pods.is_empty() {
            queue.write_buffer(&desc_buf, 0, bytemuck::cast_slice(&desc_pods));
        }

        let payload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-payload"),
            size: payload_alloc,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !pack.payload_words.is_empty() {
            queue.write_buffer(&payload_buf, 0, bytemuck::cast_slice(&pack.payload_words));
        }

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-params"),
            size: size_of::<MeshletCullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-dst-vertices"),
            size: vertex_alloc,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-dst-indices"),
            size: index_alloc,
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-draw-indirect"),
            size: size_of::<DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subsmp-meshlet-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: desc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: payload_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: vertex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: indirect_buf.as_entire_binding(),
                },
            ],
        });

        Ok(GpuMeshletBuffers {
            desc_buf,
            payload_buf,
            params_buf,
            vertex_buf,
            index_buf,
            indirect_buf,
            bind_group,
            meshlet_count,
            total_vertices: pack.total_vertices,
            total_indices: pack.total_indices,
            has_normals: pack.has_normals,
            vertex_stride_u32,
            grid_min: pack.grid_min,
            grid_step: pack.grid_step,
            compressed_vram_bytes: desc_bytes.saturating_add(payload_bytes),
            uncompressed_vram_bytes: vertex_bytes.saturating_add(index_bytes),
        })
    }

    /// Record an ordered indirect-counter reset (`index_count = 0, instance_count = 1`),
    /// an ordered per-dispatch `MeshletCullParams` upload, and a `(meshlet_count, 1, 1)` compute
    /// dispatch (2D-tiled automatically if `meshlet_count > max_compute_workgroups_per_dimension`)
    /// directly into `encoder`.
    ///
    /// Because both the indirect reset and cull-parameter upload are recorded as
    /// `encoder.copy_buffer_to_buffer` commands, callers can safely record multiple dispatches
    /// with distinct [`FrustumCullConfig`]s into one `CommandEncoder` prior to `queue.submit`.
    pub fn dispatch_cull_and_decode(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuMeshletBuffers,
        cull: &FrustumCullConfig,
    ) -> Result<(), WgpuError> {
        let norm_view_dir = cull.validate()?;
        let limits = device.limits();
        let (wg_x, wg_y) = validate_meshlet_device_limits(
            &limits,
            buffers.meshlet_count,
            buffers.desc_buf.size(),
            buffers.payload_buf.size(),
            buffers.vertex_buf.size(),
            buffers.index_buf.size(),
        )?;

        // Ordered in-encoder reset of DrawIndexedIndirectArgs to [0, 1, 0, 0, 0].
        encoder.copy_buffer_to_buffer(
            &self.reset_indirect_buf,
            0,
            &buffers.indirect_buf,
            0,
            size_of::<DrawIndexedIndirectArgs>() as u64,
        );

        if buffers.meshlet_count == 0 {
            return Ok(());
        }

        let params = MeshletCullParams {
            frustum_planes: cull.frustum_planes,
            camera_pos: [
                cull.camera_pos[0],
                cull.camera_pos[1],
                cull.camera_pos[2],
                0.0,
            ],
            view_dir: [norm_view_dir[0], norm_view_dir[1], norm_view_dir[2], 0.0],
            grid_min: [
                buffers.grid_min[0],
                buffers.grid_min[1],
                buffers.grid_min[2],
                OCT_10_INV_M,
            ],
            grid_step: [
                buffers.grid_step[0],
                buffers.grid_step[1],
                buffers.grid_step[2],
                0.0,
            ],
            meshlet_count: buffers.meshlet_count,
            has_normals: u32::from(buffers.has_normals),
            vertex_stride_u32: buffers.vertex_stride_u32,
            dispatch_row_stride: wg_x,
            cull_flags: cull.cull_flags,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        // Ordered in-encoder uniform upload via a tiny per-dispatch mapped staging buffer so
        // multiple dispatches recorded into one CommandEncoder never clobber each other's params.
        let params_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-params-staging"),
            size: size_of::<MeshletCullParams>() as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        params_staging
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::bytes_of(&params));
        params_staging.unmap();

        encoder.copy_buffer_to_buffer(
            &params_staging,
            0,
            &buffers.params_buf,
            0,
            size_of::<MeshletCullParams>() as u64,
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subsmp-meshlet-cull-and-unpack-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &buffers.bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_cull_config_helpers_and_bitflags() {
        let nc = FrustumCullConfig::no_cull();
        assert_eq!(nc.cull_flags, 0);

        let frustum = FrustumCullConfig::frustum_only([[0.0, 0.0, 0.0, 1.0]; 6]);
        assert_eq!(frustum.cull_flags, CULL_FLAG_FRUSTUM);

        let cone = FrustumCullConfig::cone_only([1.0, 2.0, 3.0]);
        assert_eq!(cone.cull_flags, CULL_FLAG_CONE);
        assert_eq!(cone.camera_pos, [1.0, 2.0, 3.0]);

        let flipped = cone.with_flip_winding(true);
        assert_eq!(flipped.cull_flags, CULL_FLAG_CONE | CULL_FLAG_FLIP_WINDING);

        let ortho = FrustumCullConfig::orthographic_cone_only([0.0, 0.0, -2.0]);
        assert_eq!(ortho.cull_flags, CULL_FLAG_CONE | CULL_FLAG_ORTHOGRAPHIC);
        assert_eq!(ortho.validate().unwrap(), [0.0, 0.0, -1.0]);

        // Zero orthographic view_dir rejected when cone culling is enabled.
        let bad_ortho = FrustumCullConfig::orthographic_cone_only([0.0, 0.0, 0.0]);
        assert!(matches!(
            bad_ortho.validate(),
            Err(WgpuError::InvalidInput(_))
        ));

        // Unknown flag bit rejected.
        let mut bad_flags = FrustumCullConfig::no_cull();
        bad_flags.cull_flags = 1 << 7;
        assert!(matches!(
            bad_flags.validate(),
            Err(WgpuError::InvalidInput(_))
        ));

        // Identity view-projection: clip box [-1,1] x [-1,1] x [0,1].
        let ident = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let cfg = FrustumCullConfig::from_view_proj(ident, [0.0, 0.0, -5.0]);
        assert_eq!(cfg.cull_flags, CULL_FLAG_FRUSTUM | CULL_FLAG_CONE);
        for p in &cfg.frustum_planes {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6, "plane not normalized: {p:?}");
            let d = p[0] * 0.0 + p[1] * 0.0 + p[2] * 0.5 + p[3];
            assert!(d > 0.0, "center point outside plane {p:?}: {d}");
        }
        let pr = cfg.frustum_planes[1];
        assert!(pr[0] * 2.0 + pr[1] * 0.0 + pr[2] * 0.5 + pr[3] < 0.0);

        let double_sided = FrustumCullConfig::from_view_proj_frustum_only(ident);
        assert_eq!(double_sided.cull_flags, CULL_FLAG_FRUSTUM);
    }

    #[test]
    fn cull_meshlet_modes_frustum_cone_flip_and_ortho() {
        // Meshlet at origin with radius 1.0 and outward +Z normal cone (half-angle ~30 deg, sin=0.5).
        let desc = GpuMeshletDesc {
            bound_sphere: [0.0, 0.0, 0.0, 1.0],
            normal_cone: [0.0, 0.0, 1.0, 0.5],
            base_qpos_x: 0,
            base_qpos_y: 0,
            base_qpos_z: 0,
            packed_meta: 0,
            payload_word_off: 0,
            vertex_out_off: 0,
            index_out_off: 0,
            payload_words: 0,
        };

        // Camera behind meshlet at (0, 0, -10) looking toward +Z:
        // perspective cone culling rejects it; frustum-only keeps it (double-sided);
        // flipped winding keeps it (front becomes back, back becomes front)!
        let pass_planes = [[0.0, 0.0, 0.0, 1.0]; 6];
        assert!(!cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, -10.0])
        ));
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::frustum_only(pass_planes)
        ));
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, -10.0]).with_flip_winding(true)
        ));

        // Camera in front at (0, 0, +10): visible normally, culled when winding is flipped!
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, 10.0])
        ));
        assert!(!cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, 10.0]).with_flip_winding(true)
        ));

        // Exact tight cone-sphere boundary: at (0, 0, -1.8), dist=1.8, cos(30°)*1.8 = 1.559 >= 1.0
        // (strictly tighter than old linear slack 0.5*1.8 + 1.0 = 1.9 > 1.8) -> culled!
        // At (0, 0, -1.1), cos(30°)*1.1 = 0.953 < 1.0 -> remains visible!
        assert!(!cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, -1.8])
        ));
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::cone_only([0.0, 0.0, -1.1])
        ));

        // Orthographic along +Z (looking at back of +Z face): culled normally, visible when flipped.
        assert!(!cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::orthographic_cone_only([0.0, 0.0, 1.0])
        ));
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::orthographic_cone_only([0.0, 0.0, 1.0]).with_flip_winding(true)
        ));

        // Orthographic along -Z (looking at front of +Z face): visible normally, culled when flipped.
        assert!(cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::orthographic_cone_only([0.0, 0.0, -1.0])
        ));
        assert!(!cull_meshlet_with_config(
            &desc,
            &FrustumCullConfig::orthographic_cone_only([0.0, 0.0, -1.0]).with_flip_winding(true)
        ));
    }

    #[test]
    fn tier2_device_limit_checks_and_dispatch_grid() {
        let default = wgpu::Limits::default();
        assert_eq!(
            compute_meshlet_dispatch_grid_for_limits(0, &default).unwrap(),
            (0, 0)
        );
        assert_eq!(
            compute_meshlet_dispatch_grid_for_limits(1, &default).unwrap(),
            (1, 1)
        );
        assert_eq!(
            compute_meshlet_dispatch_grid_for_limits(500, &default).unwrap(),
            (500, 1)
        );
        assert_eq!(
            compute_meshlet_dispatch_grid_for_limits(65_535, &default).unwrap(),
            (65_535, 1)
        );
        assert_eq!(
            compute_meshlet_dispatch_grid_for_limits(65_536, &default).unwrap(),
            (65_535, 2)
        );

        // Storage buffers per shader stage < 5 (Tier 2 binds 5 storage buffers).
        let few_storage = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 4,
            ..Default::default()
        };
        assert!(matches!(
            validate_meshlet_device_limits(&few_storage, 1, 64, 64, 64, 64),
            Err(WgpuError::LimitExceeded(_))
        ));

        // max_storage_buffer_binding_size exceeded by vertex/index/payload/desc buffers.
        let small_bind = wgpu::Limits {
            max_storage_buffer_binding_size: 1024,
            ..Default::default()
        };
        assert!(validate_meshlet_device_limits(&small_bind, 1, 64, 64, 1024, 64).is_ok());
        assert!(matches!(
            validate_meshlet_device_limits(&small_bind, 1, 64, 64, 1028, 64),
            Err(WgpuError::LimitExceeded(_))
        ));
        assert!(matches!(
            validate_meshlet_device_limits(&small_bind, 1, 64, 2048, 64, 64),
            Err(WgpuError::LimitExceeded(_))
        ));

        // max_buffer_size exceeded.
        let small_buf = wgpu::Limits {
            max_buffer_size: 512,
            ..Default::default()
        };
        assert!(matches!(
            validate_meshlet_device_limits(&small_buf, 1, 64, 64, 64, 1024),
            Err(WgpuError::LimitExceeded(_))
        ));

        // max_compute_workgroups_per_dimension exceeded.
        let small_wg = wgpu::Limits {
            max_compute_workgroups_per_dimension: 8,
            ..Default::default()
        };
        assert_eq!(
            validate_meshlet_device_limits(&small_wg, 64, 64, 64, 64, 64).unwrap(),
            (8, 8)
        );
        assert!(matches!(
            validate_meshlet_device_limits(&small_wg, 65, 64, 64, 64, 64),
            Err(WgpuError::LimitExceeded(_))
        ));
    }

    #[test]
    fn validate_meshlet_pack_delegates_to_core_validator() {
        // Construct a pack with 3 vertices, 1 triangle, bit widths (0,0,0), no normals,
        // and local triangle indices [0, 1, 5] where local index 5 >= vcount (3).
        let packed_meta = (3u32 << 16) | (1u32 << 23);
        let bad_idx_word = u32::from_le_bytes([0, 1, 5, 0]);
        let bad_pack = GpuMeshletPack {
            pos_bits: 16,
            has_normals: false,
            grid_min: [0.0, 0.0, 0.0],
            grid_step: [1.0, 1.0, 1.0],
            total_vertices: 3,
            total_indices: 3,
            meshlets: vec![GpuMeshletDesc {
                bound_sphere: [0.0, 0.0, 0.0, 1.0],
                normal_cone: [0.0, 0.0, 1.0, 1.0],
                base_qpos_x: 0,
                base_qpos_y: 0,
                base_qpos_z: 0,
                packed_meta,
                payload_word_off: 0,
                vertex_out_off: 0,
                index_out_off: 0,
                payload_words: 1,
            }],
            payload_words: vec![bad_idx_word],
        };
        assert!(matches!(
            validate_meshlet_pack(&bad_pack),
            Err(WgpuError::InvalidInput(_))
        ));
    }
}
