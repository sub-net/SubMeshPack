//! Tier 2 self-contained GPU meshlet culling and decompression compute pipeline.
//!
//! Uploads ONLY compressed meshlet descriptors (`64 B` each) and compact bit-packed meshlet
//! payloads to VRAM, then runs a single baseline-WebGPU compute dispatch (`@workgroup_size(64, 1, 1)`,
//! 1 workgroup = 1 meshlet) that performs:
//! 1. Per-meshlet frustum-plane and normal-cone backface culling on thread `0`.
//! 2. Atomic triangle-index reservation into `DrawIndexedIndirectArgs`.
//! 3. Early-exit for culled meshlets (`workgroupBarrier()` + return before touching payload).
//! 4. O(1) bit-unpacked, crack-free global-grid position decode + optional 10-bit octahedral
//!    normal decode directly into a `VERTEX | STORAGE` vertex buffer.
//! 5. Compacted `u32` triangle index emission directly into an `INDEX | STORAGE` index buffer.

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_meshpack_core::{GpuMeshletDesc, GpuMeshletPack};

use crate::WgpuError;

/// WGSL compute shader source for Tier 2 self-contained GPU meshlet cull + unpack.
pub const MESHLET_UNPACK_WGSL: &str = include_str!("shaders/meshlet_unpack.wgsl");

/// Compute workgroup size (1 workgroup = 1 meshlet, up to 64 vertices / 126 triangles).
pub const MESHLET_WORKGROUP_SIZE: u32 = 64;

const MAX_WG_PER_DIM: u32 = 65_535;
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
    grid_min: [f32; 4],
    grid_step: [f32; 4],
    meshlet_count: u32,
    has_normals: u32,
    vertex_stride_u32: u32,
    dispatch_row_stride: u32,
}

const _: () = {
    assert!(size_of::<MeshletCullParams>() == 160);
};

/// Frustum and backface normal-cone culling configuration for [`GpuMeshletPipeline::dispatch_cull_and_decode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumCullConfig {
    /// Six frustum planes `[a, b, c, d]` normalized so `ax + by + cz + d >= -radius` is inside.
    pub frustum_planes: [[f32; 4]; 6],
    /// Camera world/object-space position used for backface normal-cone culling.
    pub camera_pos: [f32; 3],
    /// When `false`, disables frustum and cone culling and decodes all meshlets deterministically.
    pub enable_cull: bool,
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
            enable_cull: false,
        }
    }

    /// Enable frustum and normal-cone culling with caller-supplied normalized planes and camera position.
    pub const fn new(frustum_planes: [[f32; 4]; 6], camera_pos: [f32; 3]) -> Self {
        Self {
            frustum_planes,
            camera_pos,
            enable_cull: true,
        }
    }

    /// Enable culling with all 6 planes set to pass everything (`[0, 0, 0, 1]`) so only
    /// backface normal-cone culling from `camera_pos` is active.
    pub const fn cone_only(camera_pos: [f32; 3]) -> Self {
        Self {
            frustum_planes: [[0.0, 0.0, 0.0, 1.0]; 6],
            camera_pos,
            enable_cull: true,
        }
    }

    /// Extract 6 normalized frustum planes from a column-major WebGPU (`z in [0, 1]`)
    /// view-projection matrix and enable frustum + backface cone culling.
    pub fn from_view_proj(view_proj: [[f32; 4]; 4], camera_pos: [f32; 3]) -> Self {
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

        let planes = [
            normalize_plane(add(r3, r0)), // Left:   x >= -w
            normalize_plane(sub(r3, r0)), // Right:  x <=  w
            normalize_plane(add(r3, r1)), // Bottom: y >= -w
            normalize_plane(sub(r3, r1)), // Top:    y <=  w
            normalize_plane(r2),          // Near:   z >=  0 (WebGPU NDC)
            normalize_plane(sub(r3, r2)), // Far:    z <=  w
        ];
        Self::new(planes, camera_pos)
    }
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
    if pack.grid_min.iter().any(|v| !v.is_finite()) || pack.grid_step.iter().any(|v| !v.is_finite())
    {
        return Err(WgpuError::InvalidInput(
            "GpuMeshletPack grid_min/grid_step must be finite",
        ));
    }
    if u32::try_from(pack.meshlets.len()).is_err() {
        return Err(WgpuError::InvalidInput(
            "GpuMeshletPack meshlet count exceeds u32",
        ));
    }
    let payload_len = pack.payload_words.len();
    for desc in &pack.meshlets {
        let meta = desc.packed_meta;
        let bx = meta & 31;
        let by = (meta >> 5) & 31;
        let bz = (meta >> 10) & 31;
        let desc_has_normals = ((meta >> 15) & 1) != 0;
        let vcount = (meta >> 16) & 127;
        let tcount = (meta >> 23) & 255;

        if bx > 16 || by > 16 || bz > 16 {
            return Err(WgpuError::InvalidInput(
                "meshlet position bit width exceeds 16",
            ));
        }
        if vcount == 0 || vcount > MESHLET_WORKGROUP_SIZE {
            return Err(WgpuError::InvalidInput(
                "meshlet vertex_count must be in 1..=64",
            ));
        }
        if tcount == 0 || tcount > 126 {
            return Err(WgpuError::InvalidInput(
                "meshlet triangle_count must be in 1..=126",
            ));
        }
        let v_end = desc
            .vertex_out_off
            .checked_add(vcount)
            .ok_or(WgpuError::InvalidInput("meshlet vertex_out_off overflow"))?;
        if v_end > pack.total_vertices {
            return Err(WgpuError::InvalidInput(
                "meshlet vertex_out_off + vcount exceeds total_vertices",
            ));
        }
        let t_indices = tcount
            .checked_mul(3)
            .ok_or(WgpuError::InvalidInput("meshlet triangle index overflow"))?;
        let i_end = desc
            .index_out_off
            .checked_add(t_indices)
            .ok_or(WgpuError::InvalidInput("meshlet index_out_off overflow"))?;
        if i_end > pack.total_indices {
            return Err(WgpuError::InvalidInput(
                "meshlet index_out_off + tcount*3 exceeds total_indices",
            ));
        }
        let pos_bits = vcount.saturating_mul(bx + by + bz);
        let pos_words = pos_bits.div_ceil(32);
        let norm_words = if desc_has_normals { vcount } else { 0 };
        let idx_words = t_indices.div_ceil(4);
        let needed_words = pos_words
            .checked_add(norm_words)
            .and_then(|w| w.checked_add(idx_words))
            .ok_or(WgpuError::InvalidInput("meshlet payload word count overflow"))?;
        if needed_words > desc.payload_words {
            return Err(WgpuError::InvalidInput(
                "meshlet payload_words smaller than required sections",
            ));
        }
        let payload_end = (desc.payload_word_off as usize)
            .checked_add(desc.payload_words as usize)
            .ok_or(WgpuError::InvalidInput("meshlet payload_word_off overflow"))?;
        if payload_end > payload_len {
            return Err(WgpuError::InvalidInput(
                "meshlet payload range exceeds payload_words buffer",
            ));
        }
    }
    Ok(())
}

#[inline]
fn compute_meshlet_dispatch_grid(meshlet_count: u32) -> (u32, u32) {
    if meshlet_count <= MAX_WG_PER_DIM {
        (meshlet_count, 1)
    } else {
        let wg_x = MAX_WG_PER_DIM;
        let wg_y = meshlet_count.div_ceil(wg_x);
        (wg_x, wg_y)
    }
}

/// Compiled `wgpu` compute pipeline for Tier 2 self-contained GPU meshlet cull + decode.
pub struct GpuMeshletPipeline {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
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

        Self { bgl, pipeline }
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

        let desc_pods: Vec<MeshletDescPod> =
            pack.meshlets.iter().map(MeshletDescPod::from).collect();
        let desc_bytes = (desc_pods.len() as u64) * (size_of::<MeshletDescPod>() as u64);
        let payload_bytes = (pack.payload_words.len() as u64) * 4;

        let vertex_bytes = u64::from(pack.total_vertices)
            .checked_mul(u64::from(vertex_stride_u32) * 4)
            .ok_or(WgpuError::InvalidInput("meshlet vertex buffer size overflow"))?;
        let index_bytes = u64::from(pack.total_indices)
            .checked_mul(4)
            .ok_or(WgpuError::InvalidInput("meshlet index buffer size overflow"))?;

        let desc_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-desc"),
            size: desc_bytes.max(size_of::<MeshletDescPod>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !desc_pods.is_empty() {
            queue.write_buffer(&desc_buf, 0, bytemuck::cast_slice(&desc_pods));
        }

        let payload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-payload"),
            size: payload_bytes.max(4),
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
            size: vertex_bytes.max(16),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subsmp-meshlet-dst-indices"),
            size: index_bytes.max(16),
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

    /// Reset `buffers.indirect_buf` (`index_count = 0, instance_count = 1`), upload `cull`
    /// parameters, and record a `(meshlet_count, 1, 1)` compute dispatch (2D-tiled automatically
    /// if `meshlet_count > 65_535`) to cull and decode visible meshlets directly on the GPU.
    pub fn dispatch_cull_and_decode(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuMeshletBuffers,
        cull: &FrustumCullConfig,
    ) {
        let reset_indirect = DrawIndexedIndirectArgs {
            index_count: 0,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(&buffers.indirect_buf, 0, bytemuck::bytes_of(&reset_indirect));

        if buffers.meshlet_count == 0 {
            return;
        }

        let (wg_x, wg_y) = compute_meshlet_dispatch_grid(buffers.meshlet_count);
        let params = MeshletCullParams {
            frustum_planes: cull.frustum_planes,
            camera_pos: [
                cull.camera_pos[0],
                cull.camera_pos[1],
                cull.camera_pos[2],
                if cull.enable_cull { 1.0 } else { 0.0 },
            ],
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
        };
        queue.write_buffer(&buffers.params_buf, 0, bytemuck::bytes_of(&params));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subsmp-meshlet-cull-and-unpack-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &buffers.bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_cull_config_helpers_normalize_planes() {
        let nc = FrustumCullConfig::no_cull();
        assert!(!nc.enable_cull);

        let cone = FrustumCullConfig::cone_only([1.0, 2.0, 3.0]);
        assert!(cone.enable_cull);
        assert_eq!(cone.camera_pos, [1.0, 2.0, 3.0]);
        assert_eq!(cone.frustum_planes[0], [0.0, 0.0, 0.0, 1.0]);

        // Identity view-projection: clip box [-1,1] x [-1,1] x [0,1].
        let ident = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let cfg = FrustumCullConfig::from_view_proj(ident, [0.0, 0.0, -5.0]);
        assert!(cfg.enable_cull);
        for p in &cfg.frustum_planes {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6, "plane not normalized: {p:?}");
            // Point (0, 0, 0.5) must be strictly inside all 6 planes.
            let d = p[0] * 0.0 + p[1] * 0.0 + p[2] * 0.5 + p[3];
            assert!(d > 0.0, "center point outside plane {p:?}: {d}");
        }
        // Point (2, 0, 0.5) must fail Right plane (index 1).
        let pr = cfg.frustum_planes[1];
        assert!(pr[0] * 2.0 + pr[1] * 0.0 + pr[2] * 0.5 + pr[3] < 0.0);
    }

    #[test]
    fn dispatch_grid_1d_and_2d() {
        assert_eq!(compute_meshlet_dispatch_grid(1), (1, 1));
        assert_eq!(compute_meshlet_dispatch_grid(500), (500, 1));
        assert_eq!(compute_meshlet_dispatch_grid(65_535), (65_535, 1));
        assert_eq!(compute_meshlet_dispatch_grid(65_536), (65_535, 2));
    }
}
